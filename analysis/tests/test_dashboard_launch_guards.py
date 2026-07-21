"""Tests for dashboard launch preconditions and configuration guards."""

from __future__ import annotations

from contextlib import nullcontext
from copy import deepcopy
import importlib
from pathlib import Path
from types import SimpleNamespace

import pytest

from analysis.dashboard.process import LaunchSpec


def _load_app_module():
    return importlib.import_module("analysis.dashboard.app")


def _spec() -> LaunchSpec:
    return LaunchSpec(stage_ids=(1,), modes=("Hybrid",), ablation="on", resume=False)


class _DummyColumn:
    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False


class _RunPanelStreamlit:
    def __init__(self, *, active_run: dict[str, object] | None, clicked: set[str] | None = None) -> None:
        self.session_state: dict[str, object] = {"active_run": active_run}
        self.clicked = clicked or set()
        self.buttons: list[dict[str, object]] = []
        self.info_messages: list[str] = []

    def markdown(self, *args, **kwargs):
        return None

    def caption(self, *args, **kwargs):
        return None

    def code(self, *args, **kwargs):
        return None

    def warning(self, *args, **kwargs):
        return None

    def error(self, *args, **kwargs):
        return None

    def success(self, *args, **kwargs):
        return None

    def info(self, message, *args, **kwargs):
        self.info_messages.append(str(message))

    def columns(self, spec, *args, **kwargs):
        count = spec if isinstance(spec, int) else len(spec)
        return [_DummyColumn() for _ in range(count)]

    def button(self, label, *args, **kwargs):
        self.buttons.append({"label": label, **kwargs})
        if kwargs.get("disabled"):
            return False
        return str(label) in self.clicked

    def download_button(self, *args, **kwargs):
        return None


class _StopDialogStreamlit:
    def __init__(self, active_run: dict[str, object]) -> None:
        self.session_state: dict[str, object] = {
            "launch_stop_confirm": {"active_run": active_run},
            "launch_stop_confirm_phrase": "STOP RUN",
        }
        self.buttons: list[dict[str, object]] = []

    def warning(self, *args, **kwargs):
        return None

    def caption(self, *args, **kwargs):
        return None

    def code(self, *args, **kwargs):
        return None

    def info(self, *args, **kwargs):
        return None

    def error(self, *args, **kwargs):
        return None

    def text_input(self, *args, **kwargs):
        return str(self.session_state.get(kwargs.get("key"), ""))

    def columns(self, spec, *args, **kwargs):
        count = spec if isinstance(spec, int) else len(spec)
        return [_DummyColumn() for _ in range(count)]

    def fragment(self, *, run_every=None):
        return lambda fn: fn

    def button(self, label, *args, **kwargs):
        self.buttons.append({"label": label, **kwargs})
        if kwargs.get("disabled"):
            return False
        return str(label) == "Stop active run now"

    def rerun(self):
        raise AssertionError("reset helper should own the rerun")


def test_collect_persistable_ui_state_excludes_maintenance_widget_keys(monkeypatch) -> None:
    app = _load_app_module()

    class FakeStreamlit:
        def __init__(self) -> None:
            self.session_state = {
                "launch_resume": True,
                "advanced_master_max_workers": 8,
                "advanced_core_detector_mode": "zscore",
                "advanced_stage_9_raw": "--ts-grid 0.1,0.2",
                "advanced_stage_10_bad": object(),
                "advanced_nm_modes": ["Hybrid"],
                "maintenance_nm_modes": ["Hybrid"],
            }

    monkeypatch.setattr(app, "st", FakeStreamlit())

    payload = app._collect_persistable_ui_state()

    assert payload["launch_resume"] is True
    assert payload["advanced_master_max_workers"] == 8
    assert payload["advanced_core_detector_mode"] == "zscore"
    assert payload["advanced_stage_9_raw"] == "--ts-grid 0.1,0.2"
    assert "advanced_stage_10_bad" not in payload
    assert "advanced_nm_modes" not in payload
    assert "maintenance_nm_modes" not in payload


@pytest.mark.parametrize(
    ("raw", "parser", "kwargs", "message"),
    (
        ("nan", "_parse_optional_float", {}, "finite"),
        ("inf", "_parse_optional_float", {}, "finite"),
        ("-1", "_parse_optional_float", {"min_value": -1.0, "min_exclusive": True}, "greater than -1"),
        ("0", "_parse_optional_int", {"min_value": 1}, "at least 1"),
    ),
)
def test_numeric_launch_override_parsers_reject_invalid_values(
    raw: str,
    parser: str,
    kwargs: dict[str, object],
    message: str,
) -> None:
    app = _load_app_module()

    with pytest.raises(ValueError, match=message):
        getattr(app, parser)(raw, "Test override", **kwargs)


def test_numeric_launch_override_parsers_accept_valid_values() -> None:
    app = _load_app_module()

    assert app._parse_optional_float("0.004", "Target CI", min_value=0.0) == pytest.approx(0.004)
    assert app._parse_optional_float("0", "Target CI", min_value=0.0) == pytest.approx(0.0)
    assert app._parse_optional_float("0.5", "Guard", min_value=-1.0, min_exclusive=True) == pytest.approx(0.5)
    assert app._parse_optional_int("250", "LoD length", min_value=1) == 250


def test_unset_streamlit_server_address_is_not_trusted_as_loopback(monkeypatch) -> None:
    app = _load_app_module()

    monkeypatch.setattr(app, "st", SimpleNamespace(get_option=lambda _name: None))

    assert app._server_address_is_loopback() is False


@pytest.mark.parametrize("address", (None, ""))
def test_dashboard_bind_guard_rejects_unset_address_without_remote_auth(monkeypatch, address) -> None:
    app = _load_app_module()

    monkeypatch.setattr(app, "st", SimpleNamespace(get_option=lambda _name: address))
    monkeypatch.delenv("MCVD_DASHBOARD_REMOTE", raising=False)
    monkeypatch.delenv("MCVD_ENABLE_STREAMLIT_AUTH", raising=False)
    monkeypatch.delenv("MCVD_TRUSTED_PROXY_AUTH", raising=False)

    message = app._dashboard_bind_guard_message()

    assert message is not None
    assert "unset/all interfaces" in message


def test_dashboard_bind_guard_allows_unset_address_in_streamlit_test_context(monkeypatch) -> None:
    app = _load_app_module()

    fake_st = SimpleNamespace(
        get_option=lambda _name: None,
        session_state={"$$STREAMLIT_INTERNAL_KEY_TESTING": {}},
    )
    monkeypatch.setattr(app, "st", fake_st)
    monkeypatch.delenv("MCVD_DASHBOARD_REMOTE", raising=False)
    monkeypatch.delenv("MCVD_ENABLE_STREAMLIT_AUTH", raising=False)
    monkeypatch.delenv("MCVD_TRUSTED_PROXY_AUTH", raising=False)

    assert app._dashboard_bind_guard_message() is None


def test_dashboard_bind_guard_rejects_non_loopback_without_remote_auth(monkeypatch) -> None:
    app = _load_app_module()

    monkeypatch.setattr(app, "st", SimpleNamespace(get_option=lambda _name: "0.0.0.0"))
    monkeypatch.delenv("MCVD_DASHBOARD_REMOTE", raising=False)
    monkeypatch.delenv("MCVD_ENABLE_STREAMLIT_AUTH", raising=False)
    monkeypatch.delenv("MCVD_TRUSTED_PROXY_AUTH", raising=False)

    message = app._dashboard_bind_guard_message()

    assert message is not None
    assert "non-loopback" in message


def test_dashboard_bind_guard_rejects_non_loopback_with_streamlit_auth_only(monkeypatch) -> None:
    app = _load_app_module()

    monkeypatch.setattr(app, "st", SimpleNamespace(get_option=lambda _name: "0.0.0.0"))
    monkeypatch.setenv("MCVD_DASHBOARD_REMOTE", "1")
    monkeypatch.setenv("MCVD_ENABLE_STREAMLIT_AUTH", "1")
    monkeypatch.delenv("MCVD_TRUSTED_PROXY_AUTH", raising=False)

    message = app._dashboard_bind_guard_message()

    assert message is not None
    assert "trusted-proxy" in message


def test_dashboard_bind_guard_allows_non_loopback_with_trusted_proxy_auth(monkeypatch) -> None:
    app = _load_app_module()

    monkeypatch.setattr(app, "st", SimpleNamespace(get_option=lambda _name: "0.0.0.0"))
    monkeypatch.setenv("MCVD_DASHBOARD_REMOTE", "1")
    monkeypatch.setenv("MCVD_TRUSTED_PROXY_AUTH", "1")

    assert app._dashboard_bind_guard_message() is None


def test_main_enforces_dashboard_bind_guard_before_render(monkeypatch) -> None:
    app = _load_app_module()

    class GuardCalled(RuntimeError):
        pass

    def fail_from_guard() -> bool:
        raise GuardCalled

    monkeypatch.setattr(app, "_enforce_dashboard_bind_guard", fail_from_guard)

    with pytest.raises(GuardCalled):
        app.main()


@pytest.mark.parametrize("action", ["delete_paths", "quarantine_paths"])
def test_delete_and_quarantine_abort_when_confirmed_preview_drifts(monkeypatch, action: str) -> None:
    app = _load_app_module()

    monkeypatch.setattr(app, "_workspace_maintenance_block_reason", lambda **_kwargs: None)
    monkeypatch.setattr(app, "preview_workspace_targets", lambda *_args, **_kwargs: ["results/new.csv"])
    monkeypatch.setattr(
        app,
        "delete_workspace_paths",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(AssertionError("delete should be blocked")),
    )
    monkeypatch.setattr(
        app,
        "quarantine_workspace_paths",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(AssertionError("quarantine should be blocked")),
    )

    level, message = app._execute_maintenance_action(
        {
            "action": action,
            "paths": ["results/old.csv"],
            "preview_paths": ["results/old.csv"],
            "include_related": True,
        }
    )

    assert level == "error"
    assert "target set changed" in message


def test_sanitize_persisted_ui_state_filters_invalid_widget_values() -> None:
    app = _load_app_module()

    sanitized = app._sanitize_persisted_ui_state(
        {
            "selected_dashboard_page": "Bogus",
            "selected_results_page": "Bad",
            "selected_modes": ["MoSK", "BadMode", "CSK"],
            "selected_stages": [1, "bad", 999, 2],
            "launch_ablation": "unsafe",
            "launch_enable_isi": False,
            "launch_isi_ablation": "both",
            "launch_isi_parallel": True,
            "launch_num_seeds": 999,
            "launch_randomize_seed_base": "true",
            "launch_seed_base": -5,
            "launch_anchor_distance_um": 75,
            "launch_adv_parallel_modes": -3,
            "launch_worker_oversubscription": "true",
            "advanced_master_max_workers": 8,
            "advanced_core_detector_mode": "zscore",
            "advanced_stage_9_raw": "--ts-grid 0.1,0.2",
            "advanced_stage_10_bad": object(),
            "advanced_nm_modes": ["Hybrid"],
            "unknown_key": "ignored",
        }
    )

    assert sanitized["selected_dashboard_page"] == app.MAIN_SECTION_OPTIONS[0]
    assert sanitized["selected_results_page"] == app.RESULTS_SECTION_OPTIONS[0]
    assert sanitized["selected_modes"] == ["MoSK", "CSK"]
    assert sanitized["selected_stages"] == [1, 2]
    assert sanitized["launch_ablation"] == "both"
    assert sanitized["launch_isi_parallel"] is False
    assert sanitized["launch_num_seeds"] == 30
    assert sanitized["launch_randomize_seed_base"] is True
    assert sanitized["launch_seed_base"] == 0
    assert sanitized["launch_anchor_distance_um"] == "75"
    assert sanitized["launch_adv_parallel_modes"] == 0
    assert sanitized["launch_worker_oversubscription"] is True
    assert sanitized["advanced_master_max_workers"] == 8
    assert sanitized["advanced_core_detector_mode"] == "zscore"
    assert sanitized["advanced_stage_9_raw"] == "--ts-grid 0.1,0.2"
    assert "advanced_stage_10_bad" not in sanitized
    assert "advanced_nm_modes" not in sanitized
    assert "unknown_key" not in sanitized


def test_render_run_panel_disables_stop_when_no_live_run(monkeypatch) -> None:
    app = _load_app_module()
    fake_st = _RunPanelStreamlit(active_run=None, clicked={"Stop run"})

    monkeypatch.setattr(app, "st", fake_st)
    monkeypatch.setattr(app, "_panel_section", lambda *args, **kwargs: nullcontext())
    monkeypatch.setattr(app, "_active_run_is_live", lambda active_run: False)
    monkeypatch.setattr(app, "_global_active_run", lambda: None)
    monkeypatch.setattr(app, "_render_live_telemetry", lambda active_run: None)
    monkeypatch.setattr(app, "stop_active_run", lambda active_run: (_ for _ in ()).throw(AssertionError("stop should be disabled")))

    app._render_run_panel(_spec(), None)

    stop_buttons = [button for button in fake_st.buttons if button["label"] == "Stop run"]
    assert stop_buttons
    assert stop_buttons[-1]["disabled"] is True
    assert fake_st.session_state.get("launch_stop_confirm") is None


def test_render_run_panel_queues_stop_confirmation_without_stopping_immediately(monkeypatch) -> None:
    app = _load_app_module()
    active_run = {
        "pid": 123,
        "process_create_time": 10.0,
        "runner": "pipeline",
        "launch_id": "run-123",
        "command_display": "python analysis/run_pipeline.py",
    }
    fake_st = _RunPanelStreamlit(active_run=active_run, clicked={"Stop run"})

    monkeypatch.setattr(app, "st", fake_st)
    monkeypatch.setattr(app, "_panel_section", lambda *args, **kwargs: nullcontext())
    monkeypatch.setattr(app, "_active_run_is_live", lambda run: run == active_run)
    monkeypatch.setattr(app, "_global_active_run", lambda: None)
    monkeypatch.setattr(app, "_render_live_telemetry", lambda active_run: None)
    monkeypatch.setattr(app, "stop_active_run", lambda active_run: (_ for _ in ()).throw(AssertionError("stop must wait for confirmation")))

    app._render_run_panel(_spec(), None)

    stop_buttons = [button for button in fake_st.buttons if button["label"] == "Stop run"]
    assert stop_buttons
    assert stop_buttons[-1]["disabled"] is False
    assert fake_st.session_state["launch_stop_confirm"]["active_run"] == active_run


def test_render_run_panel_refreshes_stale_session_from_global_active_run(monkeypatch) -> None:
    app = _load_app_module()
    stale_run = {"pid": 1, "process_create_time": 1.0}
    live_run = {
        "pid": 456,
        "process_create_time": 20.0,
        "runner": "pipeline",
        "launch_id": "run-456",
        "command_display": "python analysis/run_pipeline.py",
    }
    fake_st = _RunPanelStreamlit(active_run=stale_run)

    monkeypatch.setattr(app, "st", fake_st)
    monkeypatch.setattr(app, "_panel_section", lambda *args, **kwargs: nullcontext())
    monkeypatch.setattr(app, "_active_run_is_live", lambda run: run == live_run)
    monkeypatch.setattr(app, "_global_active_run", lambda: live_run)
    monkeypatch.setattr(app, "_render_live_telemetry", lambda active_run: None)

    app._render_run_panel(_spec(), None)

    stop_buttons = [button for button in fake_st.buttons if button["label"] == "Stop run"]
    assert stop_buttons
    assert stop_buttons[-1]["disabled"] is False
    assert fake_st.session_state["active_run"] == live_run


def test_stop_confirmation_preserves_stopped_run_snapshot(monkeypatch) -> None:
    app = _load_app_module()
    active_run = {
        "pid": 123,
        "process_create_time": 10.0,
        "runner": "pipeline",
        "launch_id": "run-123",
        "command_display": "python analysis/run_pipeline.py",
    }
    fake_st = _StopDialogStreamlit(active_run)
    notices: list[str | None] = []

    monkeypatch.setattr(app, "st", fake_st)
    monkeypatch.setattr(app, "_active_run_is_live", lambda run: run == active_run)
    monkeypatch.setattr(app, "stop_active_run", lambda run: "stopped")
    monkeypatch.setattr(app, "_mark_live_telemetry_stopped", lambda run, *, notice=None: notices.append(notice))
    monkeypatch.setattr(app, "MAINTENANCE_CONFIRM_DELAY_SECONDS", 0.0)

    app._stop_run_confirmation_dialog.__wrapped__()

    assert notices == ["Stop signal sent to the active process tree."]
    assert fake_st.session_state["launch_stop_confirm"] is None


def test_render_safe_download_button_does_not_forward_none_width(monkeypatch) -> None:
    app = _load_app_module()
    calls: list[dict[str, object]] = []

    class FakeStreamlit:
        def download_button(self, **kwargs):
            calls.append(kwargs)

        def caption(self, *_args, **_kwargs):
            raise AssertionError("caption should not be called for available payload")

    monkeypatch.setattr(app, "st", FakeStreamlit())
    monkeypatch.setattr(app, "_read_download_bytes", lambda path: (b"a,b\n1,2\n", None))

    app._render_safe_download_button("Download dataset", Path("example.csv"))

    assert calls
    assert "width" not in calls[0]


def test_workspace_checkbox_callback_syncs_batch_selection(monkeypatch) -> None:
    app = _load_app_module()
    relative_path = "results/data/example.csv"
    checkbox_key = app._workspace_checkbox_key(relative_path)

    class FakeStreamlit:
        def __init__(self) -> None:
            self.session_state = {
                checkbox_key: True,
                "workspace_batch_selection": [],
            }

    fake_st = FakeStreamlit()
    monkeypatch.setattr(app, "st", fake_st)

    app._workspace_sync_checkbox_selection(relative_path)
    assert fake_st.session_state["workspace_batch_selection"] == [relative_path]

    fake_st.session_state[checkbox_key] = False
    app._workspace_sync_checkbox_selection(relative_path)
    assert fake_st.session_state["workspace_batch_selection"] == []


def test_force_clear_locks_is_not_blocked_by_lock_files(monkeypatch, tmp_path: Path) -> None:
    app = _load_app_module()
    include_lock_files_values: list[bool] = []

    def fake_block_reason(*, include_lock_files: bool = True):
        include_lock_files_values.append(include_lock_files)
        return "lock present" if include_lock_files else None

    monkeypatch.setattr(app, "_workspace_maintenance_block_reason", fake_block_reason)
    monkeypatch.setattr(
        app,
        "force_clear_results_locks",
        lambda paths: {"removed_count": len(list(paths)), "errors": [], "removed": [], "skipped": []},
    )

    status, message = app._execute_maintenance_action(
        {"action": "force_clear_locks", "paths": [str(tmp_path / "active.lock")]}
    )

    assert include_lock_files_values == [False]
    assert status == "success"
    assert "Force-removed 1" in message


def test_force_clear_locks_still_respects_active_run_block(monkeypatch, tmp_path: Path) -> None:
    app = _load_app_module()

    monkeypatch.setattr(
        app,
        "_workspace_maintenance_block_reason",
        lambda *, include_lock_files=True: "A dashboard-launched run is active.",
    )

    status, message = app._execute_maintenance_action(
        {"action": "force_clear_locks", "paths": [str(tmp_path / "active.lock")]}
    )

    assert status == "error"
    assert "active" in message


def test_stage8_zero_point_workers_resolves_to_safe_budget() -> None:
    app = _load_app_module()

    assert app._effective_stage8_point_workers(
        0,
        12,
        stage8_selected=True,
        uses_pipeline_runner=True,
    ) == 12
    assert app._effective_stage8_point_workers(
        None,
        12,
        stage8_selected=True,
        uses_pipeline_runner=True,
    ) == 12
    assert app._effective_stage8_point_workers(
        6,
        12,
        stage8_selected=True,
        uses_pipeline_runner=True,
    ) == 6
    assert app._effective_stage8_point_workers(
        0,
        12,
        stage8_selected=False,
        uses_pipeline_runner=True,
    ) is None


@pytest.mark.parametrize("action", ("delete_paths", "quarantine_paths"))
def test_generic_maintenance_refuses_preserved_workspace_roots(monkeypatch, tmp_path: Path, action: str) -> None:
    app = _load_app_module()
    results_root = tmp_path / "results"
    roots = {
        "data": results_root / "data",
        "dashboard": results_root / "dashboard",
        "quarantine": results_root / "quarantine",
    }
    target = roots["dashboard"] / "state.json"

    monkeypatch.setattr(app, "RESULTS_ROOTS", roots)
    monkeypatch.setattr(app, "_workspace_maintenance_block_reason", lambda *, include_lock_files=True: None)
    monkeypatch.setattr(
        app,
        "delete_workspace_paths",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("preserved delete must be blocked")),
    )
    monkeypatch.setattr(
        app,
        "quarantine_workspace_paths",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("preserved quarantine must be blocked")),
    )

    status, message = app._execute_maintenance_action(
        {"action": action, "paths": [str(target)], "include_related": False}
    )

    assert status == "error"
    assert "dashboard state or quarantine" in message


@pytest.mark.parametrize(
    ("action", "expected_text"),
    (
        ("clear_threshold_cache", "threshold cache mode"),
        ("clear_lod_state", "LoD-state mode"),
    ),
)
def test_mode_scoped_cache_maintenance_rejects_empty_mode_selection(
    monkeypatch,
    action: str,
    expected_text: str,
) -> None:
    app = _load_app_module()

    monkeypatch.setattr(app, "_workspace_maintenance_block_reason", lambda include_lock_files=True: None)
    monkeypatch.setattr(app, "delete_workspace_paths", lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("empty modes must not delete reviewed paths")))
    monkeypatch.setattr(app, "run_clear_threshold_cache", lambda modes: (_ for _ in ()).throw(AssertionError("empty modes must not clear thresholds")))
    monkeypatch.setattr(app, "run_clear_lod_state", lambda specs, modes: (_ for _ in ()).throw(AssertionError("empty modes must not clear LoD state")))

    status, message = app._execute_maintenance_action(
        {
            "action": action,
            "modes": [],
            "paths": ["results/cache/example.json"],
            "preview_paths": ["results/cache/example.json"],
            "specs": ["all"],
        }
    )

    assert status == "error"
    assert expected_text in message
    assert "no-op" in message


def test_edited_yaml_config_path_preview_does_not_write_file(tmp_path, monkeypatch) -> None:
    app = _load_app_module()
    monkeypatch.setattr(app, "CONFIG_OVERRIDE_DIR", tmp_path)

    config_text = "sim:\n  dt_s: 0.01\n"
    preview_path = app._config_override_path(config_text)

    assert preview_path.parent == tmp_path
    assert not preview_path.exists()


def test_edited_yaml_preview_config_is_materialized_for_downloaded_command(tmp_path, monkeypatch) -> None:
    app = _load_app_module()
    monkeypatch.setattr(app, "CONFIG_OVERRIDE_DIR", tmp_path)

    config_text = Path("config/default.yaml").read_text(encoding="utf-8")
    config_path, payload = app._validate_and_write_config_override(config_text)
    spec = LaunchSpec(stage_ids=(1,), modes=("Hybrid",), ablation="on", config_path=config_path)
    command = app.build_command(spec)

    assert "sim" in payload
    assert Path(config_path).exists()
    assert Path(command[command.index("--config") + 1]).exists()


def test_config_preview_renders_after_advanced_launch_overrides() -> None:
    source = Path("analysis/dashboard/app.py").read_text(encoding="utf-8")
    advanced_index = source.index("launch_overrides = _render_advanced_controls(")
    preview_index = source.index("_render_config_dossier(config_preview_payload")

    assert advanced_index < preview_index


def test_guard_factor_help_names_diffusion_and_binding_timing_bases() -> None:
    source = Path("analysis/dashboard/app.py").read_text(encoding="utf-8")

    assert "3*r^2/D_eff" in source
    assert "binding_tau_factor/k_off" in source


def test_materialize_launch_config_writes_edited_yaml_once(monkeypatch, tmp_path: Path) -> None:
    app = _load_app_module()
    spec = LaunchSpec(stage_ids=(1,), modes=("Hybrid",), ablation="on", config_path=str(tmp_path / "preview.yaml"))
    writes: list[str] = []

    monkeypatch.setattr(app, "_validate_config_payload", lambda payload, *, source, **_kwargs: {})
    monkeypatch.setattr(app.yaml, "safe_load", lambda text: {"payload": text})
    monkeypatch.setattr(app, "_write_config_override", lambda text: writes.append(text) or str(tmp_path / "written.yaml"))

    ui_state = {"launch_config_mode": "Edited YAML", "launch_config_text": "sim:\n  dt_s: 0.01\n"}

    materialized = app._materialize_launch_config(spec, ui_state)

    assert writes == ["sim:\n  dt_s: 0.01\n"]
    assert materialized.config_path == str(tmp_path / "written.yaml")
    assert ui_state["launch_config_path"] == str(tmp_path / "written.yaml")


def test_config_payload_absorbing_binding_review_is_lenient_only() -> None:
    app = _load_app_module()
    cfg = deepcopy(app.load_default_config())
    cfg["binding"]["mode"] = "irreversible_capture"
    cfg["binding"].pop("allow_absorbing_binding", None)
    cfg["neurotransmitters"]["DA"]["k_off_s"] = 0.0

    with pytest.raises(ValueError, match="allow_absorbing_binding"):
        app._validate_config_payload(cfg, source="strict dashboard launch")

    reviewed = app._validate_config_payload(
        cfg,
        source="dashboard launch review",
        allow_absorbing_binding_review=True,
    )

    assert reviewed is cfg
    assert "allow_absorbing_binding" not in reviewed["binding"]


def test_workspace_explorer_uses_scroll_container_and_select_header() -> None:
    source = Path("analysis/dashboard/app.py").read_text(encoding="utf-8")

    assert 'st.caption("The current page of results scrolls inside the panel below so large folders do not stretch the whole app.")' in source
    assert 'with st.container(height=560):' in source
    assert 'header_cols[0].markdown("**Select**")' in source


def test_stage_filter_options_use_structured_stage_ids_for_02a_and_02b() -> None:
    app = _load_app_module()

    assert app._stage_filter_options([2, 12]) == [None, 2, 12]
    assert app._format_stage_filter_option(None) == "All"
    assert app._format_stage_filter_option(2) == "02A LoD vs Distance"
    assert app._format_stage_filter_option(12) == "02B Hybrid HDS Grid"


def test_stage10_advanced_controls_exclude_parent_owned_scope_flags() -> None:
    app = _load_app_module()

    assert app.STAGE_SPECIFIC_ADVANCED_EXCLUDES[10] == {"modes", "ablation", "resume"}


def test_raw_runner_passthrough_rejects_dashboard_owned_flags() -> None:
    app = _load_app_module()

    with pytest.raises(ValueError, match="dashboard-owned flags"):
        app._tokens_from_raw(
            "--nuke-results --logdir results/logs/custom",
            blocked_flags=app.RUNNER_RAW_BLOCKED_FLAGS,
            scope_label="Raw runner passthrough",
        )


def test_raw_core_passthrough_rejects_parent_owned_flags() -> None:
    app = _load_app_module()

    with pytest.raises(ValueError, match="dashboard-owned flags"):
        app._tokens_from_raw(
            "--resume --with-ctrl",
            blocked_flags=app.CORE_CHILD_RAW_BLOCKED_FLAGS,
            scope_label="Raw core-stage passthrough",
        )


def test_apply_recipe_resets_launch_form_state_but_preserves_current_page(monkeypatch) -> None:
    app = _load_app_module()
    default_config_text = app.load_default_config_text()

    class FakeStreamlit:
        def __init__(self) -> None:
            self.session_state = {
                "selected_dashboard_page": "Run setup",
                "selected_results_page": "Logs",
                "selected_stages": [11],
                "selected_modes": ["Hybrid"],
                "launch_ablation": "off",
                "launch_preset_enabled": False,
                "launch_preset": "verify",
                "launch_resume": False,
                "launch_config_mode": "Custom",
                "launch_config_text": "custom: true\n",
                "launch_config_path": r"C:\tmp\custom.yaml",
                "launch_custom_workers": 12,
                "launch_runner_raw": r"--foo C:\tmp\runner.yaml",
                "launch_run_final_raw": r"--bar C:\tmp\child.yaml",
                "advanced_master_verbose": True,
                "advanced_core_detector_mode": "raw",
                "advanced_stage_9_probe": r"C:\tmp\stage9.yaml",
            }

    fake_st = FakeStreamlit()
    monkeypatch.setattr(app, "st", fake_st)

    app._apply_recipe(app.RELEASE_RECIPES[0])

    assert fake_st.session_state["selected_dashboard_page"] == "Run setup"
    assert fake_st.session_state["selected_results_page"] == "Logs"
    assert fake_st.session_state["selected_stages"] == [1, 2, 3, 4]
    assert fake_st.session_state["selected_modes"] == ["MoSK", "CSK", "Hybrid"]
    assert fake_st.session_state["launch_ablation"] == "both"
    assert fake_st.session_state["launch_preset_enabled"] is True
    assert fake_st.session_state["launch_preset"] == "verify"
    assert fake_st.session_state["launch_resume"] is True
    assert fake_st.session_state["launch_config_mode"] == "Default"
    assert fake_st.session_state["launch_config_text"] == default_config_text
    assert fake_st.session_state["launch_config_path"] == str(app.CONFIG_PATH)
    assert fake_st.session_state["launch_custom_workers"] is None
    assert fake_st.session_state["launch_runner_raw"] == ""
    assert fake_st.session_state["launch_run_final_raw"] == ""
    assert "advanced_master_verbose" not in fake_st.session_state
    assert "advanced_core_detector_mode" not in fake_st.session_state
    assert "advanced_stage_9_probe" not in fake_st.session_state


def test_apply_ui_preset_state_restores_advanced_controls_and_clears_stale_ones(monkeypatch) -> None:
    app = _load_app_module()

    class FakeStreamlit:
        def __init__(self) -> None:
            self.session_state = {
                "selected_dashboard_page": "Run setup",
                "selected_results_page": "Logs",
                "launch_resume": False,
                "advanced_master_old": "stale",
                "advanced_core_old": "stale",
            }

    fake_st = FakeStreamlit()
    monkeypatch.setattr(app, "st", fake_st)

    app._apply_ui_preset_state(
        {
            "selected_dashboard_page": "Overview",
            "selected_results_page": "Debug",
            "launch_resume": True,
            "advanced_master_max_workers": 8,
            "advanced_core_detector_mode": "zscore",
            "advanced_stage_9_raw": "--ts-grid 0.1,0.2",
        }
    )

    assert fake_st.session_state["selected_dashboard_page"] == "Run setup"
    assert fake_st.session_state["selected_results_page"] == "Logs"
    assert fake_st.session_state["launch_resume"] is True
    assert fake_st.session_state["advanced_master_max_workers"] == 8
    assert fake_st.session_state["advanced_core_detector_mode"] == "zscore"
    assert fake_st.session_state["advanced_stage_9_raw"] == "--ts-grid 0.1,0.2"
    assert "advanced_master_old" not in fake_st.session_state
    assert "advanced_core_old" not in fake_st.session_state


def test_oect_zero_current_review_is_contextual() -> None:
    app = _load_app_module()

    review = app._oect_zero_current_review({"oect": {"I_dc_A": 0.0}})

    assert review is not None
    assert review["I_dc_A"] == 0.0
    assert review["I_dc_source"] == "explicit_zero"
    derived_review = app._oect_zero_current_review({"oect": {"gm_S": 0.005, "V_g_bias_V": 0.0}})
    assert derived_review is not None
    assert derived_review["I_dc_A"] == 0.0
    assert derived_review["I_dc_source"] == "derived_zero"
    assert app._oect_zero_current_review(
        {"oect": {"I_dc_A": 0.0, "current_mode": "zero_current_ablation"}}
    ) is None
    assert app._oect_zero_current_review(
        {"oect": {"I_dc_A": 0.0, "current_mode": "numerical_floor_override"}}
    ) is None


def test_launch_or_request_review_queues_oect_zero_current_dialog(monkeypatch) -> None:
    app = _load_app_module()

    class FakeStreamlit:
        def __init__(self) -> None:
            self.session_state = {"launch_oect_current_confirm": None}

        def error(self, *_args, **_kwargs) -> None:
            raise AssertionError("zero-current review should queue, not error")

    fake_st = FakeStreamlit()
    monkeypatch.setattr(app, "st", fake_st)
    monkeypatch.setattr(app, "_launch_review_config_payload", lambda *_args, **_kwargs: {"oect": {"I_dc_A": 0.0}})

    spec = app.LaunchSpec(stage_ids=(1,), modes=("MoSK",), resume=False)
    outcome = app._launch_or_request_review(spec, resume_reviewed=True)

    assert outcome == "queued"
    assert fake_st.session_state["launch_oect_current_confirm"]["review"]["I_dc_A"] == 0.0


def test_launch_or_request_review_queues_derived_oect_zero_current_dialog(monkeypatch) -> None:
    app = _load_app_module()

    class FakeStreamlit:
        def __init__(self) -> None:
            self.session_state = {"launch_oect_current_confirm": None}

        def error(self, *_args, **_kwargs) -> None:
            raise AssertionError("derived zero-current review should queue, not error")

    fake_st = FakeStreamlit()
    monkeypatch.setattr(app, "st", fake_st)
    monkeypatch.setattr(
        app,
        "_launch_review_config_payload",
        lambda *_args, **_kwargs: {"oect": {"gm_S": 0.005, "V_g_bias_V": 0.0}},
    )

    spec = app.LaunchSpec(stage_ids=(1,), modes=("MoSK",), resume=False)
    outcome = app._launch_or_request_review(spec, resume_reviewed=True)

    assert outcome == "queued"
    review = fake_st.session_state["launch_oect_current_confirm"]["review"]
    assert review["I_dc_A"] == 0.0
    assert review["I_dc_source"] == "derived_zero"


def test_launch_or_request_review_queues_absorbing_binding_run_once_override(monkeypatch) -> None:
    app = _load_app_module()

    class FakeStreamlit:
        def __init__(self) -> None:
            self.session_state = {"launch_safety_confirm": None}

        def error(self, *_args, **_kwargs) -> None:
            raise AssertionError("absorbing binding review should queue, not error")

    fake_st = FakeStreamlit()
    report = app.LaunchSafetyReport(
        override_warnings=(
            {
                "Source": "binding.allow_absorbing_binding",
                "Value": "false",
                "Issue": "Irreversible capture with k_off_s=0 creates absorbing receptor memory.",
                "Action": "Confirm to set the run-only opt-in.",
            },
        ),
        run_once_config_overrides={"binding.allow_absorbing_binding": True},
    )
    monkeypatch.setattr(app, "st", fake_st)
    monkeypatch.setattr(app, "_launch_review_config_payload", lambda *_args, **_kwargs: {"binding": {}})
    monkeypatch.setattr(app, "_oect_zero_current_review", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(app, "evaluate_launch_safety", lambda *_args, **_kwargs: report)

    spec = app.LaunchSpec(stage_ids=(1,), modes=("MoSK",), resume=False)
    outcome = app._launch_or_request_review(spec, resume_reviewed=True)

    assert outcome == "queued"
    payload = fake_st.session_state["launch_safety_confirm"]
    assert payload["run_once_config_overrides"] == {"binding.allow_absorbing_binding": True}
    assert payload["rows"][0]["Source"] == "binding.allow_absorbing_binding"


def test_launch_or_request_review_reports_startup_exception_without_raising(monkeypatch) -> None:
    app = _load_app_module()

    class FakeStreamlit:
        def __init__(self) -> None:
            self.session_state = {"active_run": None}
            self.errors: list[str] = []

        def error(self, message: str, *_args, **_kwargs) -> None:
            self.errors.append(str(message))

    fake_st = FakeStreamlit()
    monkeypatch.setattr(app, "st", fake_st)
    monkeypatch.setattr(app, "_launch_review_config_payload", lambda *_args, **_kwargs: {})
    monkeypatch.setattr(app, "_oect_zero_current_review", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(
        app,
        "evaluate_launch_safety",
        lambda *_args, **_kwargs: SimpleNamespace(has_errors=False, needs_confirmation=False),
    )
    monkeypatch.setattr(app, "detect_resume_candidate_paths", lambda *_args, **_kwargs: [])
    monkeypatch.setattr(app, "_active_run_is_live", lambda active_run: False)
    monkeypatch.setattr(
        app,
        "_start_dashboard_run",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(OSError("spawn failed")),
    )

    outcome = app._launch_or_request_review(_spec(), resume_reviewed=True)

    assert outcome == "blocked"
    assert fake_st.session_state["active_run"] is None
    assert fake_st.errors
    assert "Launch failed before the runner started" in fake_st.errors[0]
    assert "spawn failed" in fake_st.errors[0]


def test_apply_run_once_config_override_materializes_absorbing_opt_in(monkeypatch) -> None:
    app = _load_app_module()
    captured: dict[str, str] = {}

    monkeypatch.setattr(
        app,
        "_launch_review_config_payload",
        lambda *_args, **_kwargs: {"binding": {"mode": "irreversible_capture"}, "analysis": {}},
    )
    monkeypatch.setattr(app, "_validate_config_payload", lambda payload, *, source: payload)

    def fake_write_config(config_text: str) -> str:
        captured["config_text"] = config_text
        return r"C:\tmp\dashboard_absorbing_binding_override.yaml"

    monkeypatch.setattr(app, "_write_config_override", fake_write_config)

    spec = app.LaunchSpec(stage_ids=(1,), modes=("MoSK",), resume=False)
    launch_spec, launch_ui_state = app._apply_run_once_config_overrides(
        spec,
        {"launch_config_mode": "Edited YAML"},
        {"binding.allow_absorbing_binding": True},
    )

    payload = app.yaml.safe_load(captured["config_text"])
    assert launch_spec.config_path == r"C:\tmp\dashboard_absorbing_binding_override.yaml"
    assert launch_ui_state["launch_config_mode"] == "Edited YAML"
    assert "launch_config_path" not in launch_ui_state
    assert payload["binding"]["allow_absorbing_binding"] is True
    assert payload["analysis"]["dashboard_run_once_config_override"] == {"binding.allow_absorbing_binding": True}


def test_apply_run_once_launch_overrides_validates_budget_and_config_together(monkeypatch) -> None:
    app = _load_app_module()
    captured: dict[str, str] = {}

    monkeypatch.setattr(
        app,
        "_launch_review_config_payload",
        lambda *_args, **_kwargs: {
            "binding": {"mode": "irreversible_capture"},
            "pipeline": {"max_samples_per_symbol": 1, "sequence_length": 1000},
            "analysis": {},
        },
    )

    def fake_validate(payload, *, source: str):
        assert source == "dashboard run-only launch override"
        assert payload["binding"]["allow_absorbing_binding"] is True
        assert payload["pipeline"]["max_samples_per_symbol"] == 10_000_000
        assert payload["pipeline"]["sequence_length"] == 400
        return payload

    monkeypatch.setattr(app, "_validate_config_payload", fake_validate)

    def fake_write_config(config_text: str) -> str:
        captured["config_text"] = config_text
        return r"C:\tmp\dashboard_combined_override.yaml"

    monkeypatch.setattr(app, "_write_config_override", fake_write_config)

    spec = app.LaunchSpec(stage_ids=(1,), modes=("MoSK",), resume=False)
    launch_spec, launch_ui_state = app._apply_run_once_launch_overrides(
        spec,
        {"launch_config_mode": "Edited YAML"},
        budget_overrides={"pipeline.max_samples_per_symbol": 10_000_000},
        config_overrides={"binding.allow_absorbing_binding": True},
    )

    payload = app.yaml.safe_load(captured["config_text"])
    assert launch_spec.config_path == r"C:\tmp\dashboard_combined_override.yaml"
    assert launch_ui_state["launch_config_mode"] == "Edited YAML"
    assert "launch_config_path" not in launch_ui_state
    assert payload["binding"]["allow_absorbing_binding"] is True
    assert payload["pipeline"]["max_samples_per_symbol"] == 10_000_000
    assert payload["pipeline"]["sequence_length"] == 400
    assert payload["analysis"]["dashboard_run_once_budget_override"] == {"pipeline.max_samples_per_symbol": 10_000_000}
    assert payload["analysis"]["dashboard_run_once_config_override"] == {"binding.allow_absorbing_binding": True}


def test_apply_run_once_launch_overrides_validates_effective_launch_sequence_length(monkeypatch) -> None:
    app = _load_app_module()
    captured: dict[str, str] = {}

    def launch_payload(*_args, **_kwargs):
        payload = deepcopy(app.load_default_config())
        payload["sim"]["dt_s"] = 0.001
        payload["pipeline"]["symbol_period_s"] = 50.0
        payload["pipeline"]["sequence_length"] = 1000
        payload["pipeline"]["max_total_sequence_samples"] = 1
        return payload

    monkeypatch.setattr(app, "_launch_review_config_payload", launch_payload)

    def fake_write_config(config_text: str) -> str:
        captured["config_text"] = config_text
        return r"C:\tmp\dashboard_effective_sequence_override.yaml"

    monkeypatch.setattr(app, "_write_config_override", fake_write_config)

    spec = app.LaunchSpec(stage_ids=(1,), modes=("MoSK",), resume=False, sequence_length=400)
    launch_spec, _launch_ui_state = app._apply_run_once_launch_overrides(
        spec,
        {"launch_config_mode": "Edited YAML"},
        budget_overrides={"pipeline.max_total_sequence_samples": 20_000_000},
    )

    payload = app.yaml.safe_load(captured["config_text"])
    assert launch_spec.config_path == r"C:\tmp\dashboard_effective_sequence_override.yaml"
    assert payload["pipeline"]["sequence_length"] == 400
    assert payload["pipeline"]["max_total_sequence_samples"] == 20_000_000


def test_apply_run_once_oect_current_floor_override_materializes_config(monkeypatch) -> None:
    app = _load_app_module()
    captured: dict[str, str] = {}

    monkeypatch.setattr(
        app,
        "_launch_review_config_payload",
        lambda *_args, **_kwargs: {"oect": {"I_dc_A": 0.0, "I_dc_floor_A": 2e-6}},
    )
    monkeypatch.setattr(app, "_validate_config_payload", lambda payload, *, source: payload)

    def fake_write_config(config_text: str) -> str:
        captured["config_text"] = config_text
        return r"C:\tmp\dashboard_oect_override.yaml"

    monkeypatch.setattr(app, "_write_config_override", fake_write_config)

    spec = app.LaunchSpec(stage_ids=(1,), modes=("MoSK",), resume=False)
    launch_spec, launch_ui_state = app._apply_run_once_oect_current_mode(
        spec,
        {"launch_config_mode": "Default"},
        app.OECT_FLOOR_CURRENT_MODE,
    )

    payload = app.yaml.safe_load(captured["config_text"])
    assert launch_spec.config_path == r"C:\tmp\dashboard_oect_override.yaml"
    assert launch_ui_state["launch_config_mode"] == "Default"
    assert "launch_config_path" not in launch_ui_state
    assert payload["oect"]["current_mode"] == "numerical_floor_override"
    assert payload["oect"]["I_dc_A_user"] == 0.0
    assert payload["oect"]["I_dc_A_resolved"] == 2e-6


def test_start_dashboard_run_keeps_materialized_run_only_config(monkeypatch) -> None:
    app = _load_app_module()
    captured: dict[str, object] = {}

    class FakeStreamlit:
        def __init__(self) -> None:
            self.session_state: dict[str, object] = {}

        def rerun(self) -> None:
            captured["rerun"] = True

    def fail_materialize(*_args, **_kwargs):
        raise AssertionError("run-only generated configs must not be rematerialized from UI state")

    def fake_launch_background_process(spec, *, ui_state):
        captured["spec"] = spec
        captured["ui_state"] = dict(ui_state)
        return {"pid": 123}

    monkeypatch.setattr(app, "st", FakeStreamlit())
    monkeypatch.setattr(app, "_materialize_launch_config", fail_materialize)
    monkeypatch.setattr(app, "launch_background_process", fake_launch_background_process)
    monkeypatch.setattr(app, "_clear_dashboard_caches", lambda: None)

    spec = app.LaunchSpec(
        stage_ids=(1,),
        modes=("MoSK",),
        resume=False,
        config_path=r"C:\tmp\dashboard_absorbing_binding_override.yaml",
    )
    app._start_dashboard_run(
        spec,
        ui_state_override={"launch_config_mode": "Edited YAML", "launch_config_text": "binding: {}"},
        config_already_materialized=True,
    )

    assert captured["rerun"] is True
    assert captured["spec"] == spec
    assert captured["ui_state"] == {"launch_config_mode": "Edited YAML", "launch_config_text": "binding: {}"}
    assert app.st.session_state["active_run"] == {"pid": 123}


def test_render_stage_selector_preserves_explicit_empty_selection(monkeypatch) -> None:
    app = _load_app_module()

    class DummyColumn:
        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

    class FakeStreamlit:
        def __init__(self) -> None:
            self.session_state = {"selected_stages": []}

        def columns(self, count, gap=None):
            return [DummyColumn() for _ in range(count)]

        def checkbox(self, label, key, disabled=False, help=None):
            return None

        def caption(self, text):
            return None

    fake_st = FakeStreamlit()
    monkeypatch.setattr(app, "st", fake_st)
    entries = [
        SimpleNamespace(stage_id=1, title="Stage 1", description="Calibration"),
        SimpleNamespace(stage_id=2, title="Stage 2", description="LoD"),
    ]

    selected = app._render_stage_selector(entries, modes=["MoSK"])

    assert selected == []
    assert fake_st.session_state["selected_stages"] == []
    assert fake_st.session_state["stage_toggle_1"] is False
    assert fake_st.session_state["stage_toggle_2"] is False


def test_render_stage_selector_preserves_existing_click_when_another_toggle_key_is_missing(monkeypatch) -> None:
    app = _load_app_module()

    class FakeStreamlit:
        def __init__(self) -> None:
            self.session_state = {
                "selected_stages": [1],
                "_stage_toggle_sync_signature": ((1,), True),
                "stage_toggle_1": True,
                "stage_toggle_2": True,
            }

        def columns(self, count, gap=None):
            return [_DummyColumn() for _ in range(count)]

        def checkbox(self, label, key, disabled=False, help=None):
            return None

        def caption(self, text):
            return None

    fake_st = FakeStreamlit()
    monkeypatch.setattr(app, "st", fake_st)
    entries = [
        SimpleNamespace(stage_id=1, title="Stage 1", description="Calibration"),
        SimpleNamespace(stage_id=2, title="Stage 2", description="LoD"),
        SimpleNamespace(stage_id=3, title="Stage 3", description="Device FoM"),
    ]

    selected = app._render_stage_selector(entries, modes=["Hybrid"])

    assert selected == [1, 2]
    assert fake_st.session_state["stage_toggle_2"] is True
    assert fake_st.session_state["stage_toggle_3"] is False
    assert fake_st.session_state["_stage_toggle_sync_signature"] == ((1, 2), True)


def test_render_stage_selector_keeps_stage12_disabled_without_hybrid(monkeypatch) -> None:
    app = _load_app_module()

    class FakeStreamlit:
        def __init__(self) -> None:
            self.session_state = {
                "selected_stages": [1, 12],
                "_stage_toggle_sync_signature": ((1, 12), True),
                "stage_toggle_1": True,
                "stage_toggle_12": True,
            }

        def columns(self, count, gap=None):
            return [_DummyColumn() for _ in range(count)]

        def checkbox(self, label, key, disabled=False, help=None):
            return None

        def caption(self, text):
            return None

    fake_st = FakeStreamlit()
    monkeypatch.setattr(app, "st", fake_st)
    entries = [
        SimpleNamespace(stage_id=1, title="Stage 1", description="Calibration"),
        SimpleNamespace(stage_id=12, title="Stage 12", description="Hybrid HDS"),
    ]

    selected = app._render_stage_selector(entries, modes=["MoSK"])

    assert selected == [1]
    assert fake_st.session_state["stage_toggle_12"] is False
    assert fake_st.session_state["_stage_toggle_sync_signature"] == ((1,), False)


def test_restorable_active_run_rejects_pid_only_run_without_process_identity(monkeypatch) -> None:
    app = _load_app_module()

    monkeypatch.setattr(app, "active_run_is_running", lambda active_run: False)

    active_run = {"pid": 123, "process_create_time": None}

    assert app._restorable_active_run(active_run) is None


def test_restorable_active_run_rejects_malformed_live_restored_state(monkeypatch) -> None:
    app = _load_app_module()

    monkeypatch.setattr(app, "active_run_is_running", lambda active_run: True)

    active_run = {"pid": 123, "process_create_time": 10.0, "started_at": 10.0}

    assert app._restorable_active_run(active_run) is None


def test_overview_beacon_signal_prefers_active_run(monkeypatch) -> None:
    app = _load_app_module()
    monkeypatch.setattr(app, "active_run_is_running", lambda active_run: True)
    monkeypatch.setattr(app.time, "time", lambda: 130.0)

    signal = app._overview_beacon_signal(
        {"recent_artifacts": []},
        {"pid": 123, "runner": "run_pipeline.py", "started_at": 100.0},
    )

    assert signal == {
        "state": "active",
        "label": "Run active",
        "detail": "run pipeline live for 30s",
    }


def test_overview_beacon_signal_reports_recent_outputs_before_idle(monkeypatch) -> None:
    app = _load_app_module()
    monkeypatch.setattr(app, "active_run_is_running", lambda active_run: False)
    monkeypatch.setattr(app.time, "time", lambda: 4000.0)

    recent_signal = app._overview_beacon_signal(
        {"recent_artifacts": [{"modified": 3820.0}]},
        None,
    )
    idle_signal = app._overview_beacon_signal(
        {"recent_artifacts": [{"modified": 1.0}]},
        None,
    )

    assert recent_signal == {
        "state": "recent",
        "label": "Recent outputs",
        "detail": "Updated 3m 0s ago",
    }
    assert idle_signal == {
        "state": "idle",
        "label": "Idle",
        "detail": "No live run or recent outputs",
    }


def test_overview_vitals_report_active_stage_live_locks_and_fresh_outputs(monkeypatch) -> None:
    app = _load_app_module()

    class FakeStreamlit:
        def __init__(self) -> None:
            self.session_state = {"selected_stages": [1, 2, 3]}

    monkeypatch.setattr(app, "st", FakeStreamlit())
    monkeypatch.setattr(app, "active_run_is_running", lambda active_run: True)
    monkeypatch.setattr(app.time, "time", lambda: 4000.0)
    monkeypatch.setattr(app, "load_progress_state", lambda path: object())
    monkeypatch.setattr(app, "stage_statuses", lambda progress, stage_ids, running: [object()])
    monkeypatch.setattr(app, "current_stage", lambda models: SimpleNamespace(stage_id=2, status="running"))
    monkeypatch.setattr(app, "active_results_locks", lambda limit=50: ["lock_a", "lock_b"])
    monkeypatch.setattr(app, "stale_results_locks", lambda stale_after_minutes=30.0: [])

    vitals = app._overview_vitals(
        {"counts": {"quarantine_items": 0}, "recent_artifacts": [{"modified": 3940.0}]},
        {"pid": 123, "progress_path": "progress.json", "stage_ids": (1, 2, 3)},
    )

    assert vitals == [
        {"label": "Stage", "value": "02A", "detail": "Running", "tone": "info"},
        {"label": "Health", "value": "Live", "detail": "2 writer lock(s)", "tone": "info"},
        {"label": "Outputs", "value": "Fresh", "detail": "1m 0s ago", "tone": "info"},
    ]


def test_overview_vitals_surface_stage_plan_and_stale_lock_errors(monkeypatch) -> None:
    app = _load_app_module()

    class FakeStreamlit:
        def __init__(self) -> None:
            self.session_state = {"selected_stages": [1, 4, 9]}

    monkeypatch.setattr(app, "st", FakeStreamlit())
    monkeypatch.setattr(app, "active_run_is_running", lambda active_run: False)
    monkeypatch.setattr(app.time, "time", lambda: 4000.0)
    monkeypatch.setattr(app, "active_results_locks", lambda limit=50: [])
    monkeypatch.setattr(app, "stale_results_locks", lambda stale_after_minutes=30.0: [{"path": "a.lock"}, {"path": "b.lock"}])

    vitals = app._overview_vitals(
        {"counts": {"quarantine_items": 1}, "recent_artifacts": [{"modified": 100.0}]},
        None,
    )

    assert vitals == [
        {"label": "Plan", "value": "3", "detail": "stages armed", "tone": "idle"},
        {"label": "Health", "value": "Error", "detail": "2 stale lock(s)", "tone": "error"},
        {"label": "Outputs", "value": "Quiet", "detail": "1h 5m 0s ago", "tone": "idle"},
    ]


def test_task_context_details_extract_mode_scope_ctrl_and_parent(monkeypatch) -> None:
    app = _load_app_module()
    monkeypatch.setattr(app.time, "time", lambda: 100.0)

    task = SimpleNamespace(
        key=["dist", "Hybrid", "LoD_vs_distance", 75.0],
        parent=["sweep", "Hybrid", "LoD_vs_distance"],
        label="Hybrid | CTRL off | LoD vs distance",
        updated_at=70.0,
    )

    assert app._task_context_details(task) == [
        "Mode: Hybrid",
        "Scope: LoD vs distance",
        "Distance: 75.0 um",
        "Parent: LoD vs distance",
        "CTRL: off",
        "Updated 30s ago",
    ]


def test_task_context_details_prefers_parent_scope_for_generic_dist_key(monkeypatch) -> None:
    app = _load_app_module()
    monkeypatch.setattr(app.time, "time", lambda: 100.0)

    task = SimpleNamespace(
        key=["dist", "Hybrid", "LoD", 75.0],
        parent=["sweep", "Hybrid", "LoD_vs_distance"],
        label="Hybrid | CTRL on | LoD vs distance",
        updated_at=70.0,
    )

    assert app._task_context_details(task)[0:5] == [
        "Mode: Hybrid",
        "Scope: LoD vs distance",
        "Distance: 75.0 um",
        "Parent: LoD vs distance",
        "CTRL: on",
    ]


def test_worker_label_details_preserve_all_fragments() -> None:
    app = _load_app_module()

    parts = app._worker_label_details("Hybrid | CTRL off | SER vs Nm | Nm=1500 | seed 7")

    assert parts == ["Hybrid", "CTRL off", "SER vs Nm", "Nm=1500", "seed 7"]


@pytest.mark.parametrize(
    ("spec", "expected"),
    (
        (
            LaunchSpec(stage_ids=(9,), ablation="on", ablation_parallel=True, share_ablation_workers=True),
            ("CTRL scheduling", "CTRL on only", "branch-concurrency worker controls are inactive"),
        ),
        (
            LaunchSpec(stage_ids=(9,), ablation="both", ablation_parallel=False, share_ablation_workers=True),
            ("CTRL scheduling", "Sequential branches", "run one after the other"),
        ),
        (
            LaunchSpec(stage_ids=(9,), ablation="both", ablation_parallel=True, share_ablation_workers=True),
            ("CTRL scheduling", "Concurrent shared pool", "shared across both CTRL branches"),
        ),
        (
            LaunchSpec(stage_ids=(9,), ablation="both", ablation_parallel=True, ablation_total_worker_budget=True),
            ("CTRL scheduling", "Concurrent isolated pools", "split across both CTRL branches"),
        ),
    ),
)
def test_ctrl_worker_summary_reports_branch_mode_and_concurrency(spec: LaunchSpec, expected: tuple[str, str, str]) -> None:
    app = _load_app_module()

    label, value, detail = app._ctrl_worker_summary(spec)

    assert label == expected[0]
    assert value == expected[1]
    assert expected[2] in detail


def test_start_clean_dashboard_run_refuses_when_workspace_is_locked(monkeypatch) -> None:
    app = _load_app_module()
    notices: list[tuple[str, str]] = []
    launches: list[LaunchSpec] = []

    monkeypatch.setattr(app, "_workspace_maintenance_block_reason", lambda: "A dashboard-launched run is still active.")
    monkeypatch.setattr(app, "_queue_workspace_notice", lambda level, message: notices.append((level, message)))
    monkeypatch.setattr(app, "run_stage_reset", lambda stage_tokens: {"removed_count": len(stage_tokens)})
    monkeypatch.setattr(app, "_start_dashboard_run", lambda spec, **_kwargs: launches.append(spec))

    result = app._start_clean_dashboard_run(_spec())

    assert result is False
    assert not launches
    assert notices == [("error", "Clean launch is disabled. A dashboard-launched run is still active.")]


def test_default_resume_launch_queues_artifact_review_when_candidates_exist(monkeypatch) -> None:
    app = _load_app_module()
    candidate = Path("results/data/ser_vs_nm_hybrid.csv")
    launches: list[LaunchSpec] = []

    class DummyColumn:
        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

    class FakeStreamlit:
        def __init__(self) -> None:
            self.session_state: dict[str, object] = {"active_run": None}

        def markdown(self, *args, **kwargs):
            return None

        def caption(self, *args, **kwargs):
            return None

        def code(self, *args, **kwargs):
            return None

        def warning(self, *args, **kwargs):
            return None

        def columns(self, spec, *args, **kwargs):
            count = len(spec) if not isinstance(spec, int) else spec
            return [DummyColumn() for _ in range(count)]

        def button(self, label, *args, **kwargs):
            return label == "Launch run"

        def download_button(self, *args, **kwargs):
            return None

    fake_st = FakeStreamlit()
    spec = LaunchSpec(stage_ids=(1,), modes=("Hybrid",), ablation="on")

    monkeypatch.setattr(app, "st", fake_st)
    monkeypatch.setattr(app, "_panel_section", lambda *args, **kwargs: nullcontext())
    monkeypatch.setattr(app, "build_command", lambda launch_spec: ["python", "analysis/run_core_stages.py"])
    monkeypatch.setattr(app, "format_command", lambda command: " ".join(command))
    monkeypatch.setattr(app, "_active_run_is_live", lambda active_run: False)
    monkeypatch.setattr(app, "_global_active_run", lambda: None)
    monkeypatch.setattr(app, "detect_resume_candidate_paths", lambda launch_spec: [candidate])
    monkeypatch.setattr(app, "build_resume_comparison_context", lambda launch_spec, paths: {"artifact_rows": []})
    monkeypatch.setattr(app, "repo_relative", lambda path: str(path).replace("\\", "/"))
    monkeypatch.setattr(app, "_start_dashboard_run", lambda launch_spec, **_kwargs: launches.append(launch_spec))
    monkeypatch.setattr(app, "_render_live_telemetry", lambda active_run: None)

    assert spec.resume is True

    app._render_run_panel(spec, None)

    pending_review = fake_st.session_state.get("launch_resume_confirm")
    assert isinstance(pending_review, dict)
    assert pending_review["spec"] == spec
    assert pending_review["preview_paths"] == ["results/data/ser_vs_nm_hybrid.csv"]
    assert launches == []


def test_start_clean_dashboard_run_does_not_delete_before_launch(monkeypatch, tmp_path) -> None:
    app = _load_app_module()
    target = tmp_path / "results" / "data" / "ser_vs_nm_hybrid.csv"
    target.parent.mkdir(parents=True)
    target.write_text("Nm,ser\n100,0.1\n", encoding="utf-8")
    notices: list[tuple[str, str]] = []

    monkeypatch.setattr(app, "_workspace_maintenance_block_reason", lambda: None)
    monkeypatch.setattr(app, "_queue_workspace_notice", lambda level, message: notices.append((level, message)))
    monkeypatch.setattr(app, "preview_stage_reset", lambda stage_tokens: [target])
    monkeypatch.setattr(app, "run_stage_reset", lambda stage_tokens: (_ for _ in ()).throw(AssertionError("prelaunch delete")))
    monkeypatch.setattr(app, "_capture_ui_preset_state", lambda: {})
    monkeypatch.setattr(app, "_start_dashboard_run", lambda spec, **_kwargs: (_ for _ in ()).throw(RuntimeError("spawn failed")))

    result = app._start_clean_dashboard_run(_spec())

    assert result is False
    assert target.exists()
    assert notices[-1][0] == "error"
    assert "Existing results were left in place" in notices[-1][1]


def test_start_scoped_clean_dashboard_run_queues_cleanup_manifest(monkeypatch) -> None:
    app = _load_app_module()
    notices: list[tuple[str, str]] = []
    launches: list[LaunchSpec] = []

    monkeypatch.setattr(app, "_workspace_maintenance_block_reason", lambda: None)
    monkeypatch.setattr(app, "_queue_workspace_notice", lambda level, message: notices.append((level, message)))
    monkeypatch.setattr(
        app,
        "plan_stage_reset_scope",
        lambda stage_tokens, modes, ablation: {
            "selective_targets": [Path("results/data/lod_vs_distance_hybrid.csv")],
            "preserved_other_scope": [],
            "preserved_shared_outputs": [],
        },
    )
    monkeypatch.setattr(app, "delete_workspace_paths", lambda paths, include_related: (_ for _ in ()).throw(AssertionError("prelaunch delete")))
    monkeypatch.setattr(app, "_capture_ui_preset_state", lambda: {})
    monkeypatch.setattr(app, "_start_dashboard_run", lambda spec, **_kwargs: launches.append(spec))

    result = app._start_scoped_clean_dashboard_run(_spec())

    assert result is True
    assert len(launches) == 1
    assert launches[0].resume is False
    assert tuple(path.replace("\\", "/") for path in launches[0].clean_paths) == ("results/data/lod_vs_distance_hybrid.csv",)
    assert launches[0].clean_include_related is True
    assert notices[-1][0] == "info"


def test_clean_launch_uses_reviewed_targets_when_confirmation_supplies_them(monkeypatch) -> None:
    app = _load_app_module()
    launches: list[LaunchSpec] = []
    reviewed_target = Path("results/data/reviewed_clean.csv")

    monkeypatch.setattr(app, "_workspace_maintenance_block_reason", lambda: None)
    monkeypatch.setattr(app, "_queue_workspace_notice", lambda level, message: None)
    monkeypatch.setattr(app, "preview_stage_reset", lambda stage_tokens: (_ for _ in ()).throw(AssertionError("recomputed clean targets")))
    monkeypatch.setattr(app, "_capture_ui_preset_state", lambda: {})
    monkeypatch.setattr(app, "_start_dashboard_run", lambda spec, **_kwargs: launches.append(spec))

    result = app._start_clean_dashboard_run(_spec(), clean_targets=[reviewed_target])

    assert result is True
    assert tuple(path.replace("\\", "/") for path in launches[0].clean_paths) == ("results/data/reviewed_clean.csv",)
    assert launches[0].clean_include_related is False


def test_scoped_clean_launch_uses_reviewed_targets_when_confirmation_supplies_them(monkeypatch) -> None:
    app = _load_app_module()
    launches: list[LaunchSpec] = []
    reviewed_target = Path("results/data/reviewed_scoped.csv")

    monkeypatch.setattr(app, "_workspace_maintenance_block_reason", lambda: None)
    monkeypatch.setattr(app, "_queue_workspace_notice", lambda level, message: None)
    monkeypatch.setattr(app, "plan_stage_reset_scope", lambda stage_tokens, modes, ablation: (_ for _ in ()).throw(AssertionError("recomputed scoped targets")))
    monkeypatch.setattr(app, "_capture_ui_preset_state", lambda: {})
    monkeypatch.setattr(app, "_start_dashboard_run", lambda spec, **_kwargs: launches.append(spec))

    result = app._start_scoped_clean_dashboard_run(_spec(), clean_targets=[reviewed_target], preserved_count=3)

    assert result is True
    assert tuple(path.replace("\\", "/") for path in launches[0].clean_paths) == ("results/data/reviewed_scoped.csv",)
    assert launches[0].clean_include_related is True


def test_maintenance_reset_stage_uses_reviewed_paths(monkeypatch) -> None:
    app = _load_app_module()
    deleted: list[Path] = []

    monkeypatch.setattr(app, "_workspace_maintenance_block_reason", lambda include_lock_files=True: None)
    monkeypatch.setattr(app, "run_stage_reset", lambda stage_tokens: (_ for _ in ()).throw(AssertionError("recomputed reset")))
    monkeypatch.setattr(
        app,
        "delete_workspace_paths",
        lambda paths, include_related=False: deleted.extend(paths) or {"removed_count": len(paths), "errors": []},
    )

    level, message = app._execute_maintenance_action(
        {
            "action": "reset_stage",
            "stage_tokens": [1],
            "preview_paths": ["results/data/ser_vs_nm_hybrid.csv"],
            "paths": ["results/data/ser_vs_nm_hybrid.csv"],
        }
    )

    assert level == "success"
    assert "reviewed" in message
    assert deleted == [Path("results/data/ser_vs_nm_hybrid.csv")]


def test_maintenance_clear_nm_aborts_when_preview_changes(monkeypatch) -> None:
    app = _load_app_module()

    monkeypatch.setattr(app, "_workspace_maintenance_block_reason", lambda include_lock_files=True: None)
    monkeypatch.setattr(app, "preview_clear_nm", lambda nm_values, modes=None: [Path("results/data/new.csv")])
    monkeypatch.setattr(app, "run_clear_nm", lambda nm_values, modes: (_ for _ in ()).throw(AssertionError("drift should abort")))

    level, message = app._execute_maintenance_action(
        {
            "action": "clear_nm",
            "nm_values": [100],
            "modes": ["Hybrid"],
            "preview_paths": ["results/data/old.csv"],
        }
    )

    assert level == "error"
    assert "target set changed" in message


def test_clear_stale_locks_revalidates_reviewed_paths_before_force_delete(monkeypatch) -> None:
    app = _load_app_module()
    removed_batches: list[list[Path]] = []

    current_stale = Path("results/data/still_stale.csv.lock")
    no_longer_stale = Path("results/data/recreated.csv.lock")

    monkeypatch.setattr(app, "_workspace_maintenance_block_reason", lambda include_lock_files=True: None)
    monkeypatch.setattr(
        app,
        "stale_results_locks",
        lambda stale_after_minutes=30.0: [{"path": str(current_stale)}],
    )
    monkeypatch.setattr(
        app,
        "force_clear_results_locks",
        lambda paths: removed_batches.append(list(paths)) or {"removed": [str(path) for path in paths], "removed_count": len(paths), "errors": [], "skipped": []},
    )

    level, message = app._execute_maintenance_action(
        {
            "action": "clear_stale_locks",
            "paths": [str(no_longer_stale), str(current_stale)],
            "stale_after_minutes": 30.0,
        }
    )

    assert level == "success"
    assert "Removed 1 stale lock" in message
    assert removed_batches == [[current_stale]]


def test_restore_persisted_dashboard_state_ignores_active_run_without_process_identity(monkeypatch) -> None:
    app = _load_app_module()

    class FakeStreamlit:
        def __init__(self) -> None:
            self.session_state: dict[str, object] = {}

    fake_st = FakeStreamlit()
    monkeypatch.setattr(app, "st", fake_st)
    monkeypatch.setattr(
        app,
        "load_dashboard_run_state",
        lambda: {"ui_state": {"launch_resume": True}, "active_run": {"pid": 123, "launch_id": "old-run"}},
    )

    app._restore_persisted_dashboard_state()

    assert fake_st.session_state["launch_resume"] is True
    assert fake_st.session_state.get("active_run") is None
    assert fake_st.session_state.get("_active_run_restored") is None
    assert fake_st.session_state["_dashboard_state_restored"] is True


def test_restore_persisted_dashboard_state_ignores_malformed_live_active_run(monkeypatch) -> None:
    app = _load_app_module()

    class FakeStreamlit:
        def __init__(self) -> None:
            self.session_state: dict[str, object] = {}

    malformed_active_run = {"pid": 123, "process_create_time": 10.0, "started_at": 10.0}
    fake_st = FakeStreamlit()
    monkeypatch.setattr(app, "st", fake_st)
    monkeypatch.setattr(
        app,
        "load_dashboard_run_state",
        lambda: {"ui_state": {"launch_resume": True}, "active_run": malformed_active_run},
    )
    monkeypatch.setattr(app, "active_run_is_running", lambda candidate: candidate == malformed_active_run)

    app._restore_persisted_dashboard_state()

    assert fake_st.session_state["launch_resume"] is True
    assert fake_st.session_state.get("active_run") is None
    assert fake_st.session_state.get("_active_run_restored") is None
    assert fake_st.session_state["_dashboard_state_restored"] is True


def test_restore_persisted_dashboard_state_restores_live_active_run(monkeypatch) -> None:
    app = _load_app_module()

    class FakeStreamlit:
        def __init__(self) -> None:
            self.session_state: dict[str, object] = {}

    active_run = {
        "pid": 123,
        "process_create_time": 10.0,
        "launch_id": "live-run",
        "session_id": "live-run",
        "started_at": 10.0,
        "runner": "pipeline",
        "label": "Pipeline run",
        "log_path": "results/logs/dashboard/run.log",
        "command_display": "python analysis/run_pipeline.py",
    }
    fake_st = FakeStreamlit()
    monkeypatch.setattr(app, "st", fake_st)
    monkeypatch.setattr(
        app,
        "load_dashboard_run_state",
        lambda: {"ui_state": {"launch_resume": True}, "active_run": active_run},
    )
    monkeypatch.setattr(app, "active_run_is_running", lambda candidate: candidate == active_run)

    app._restore_persisted_dashboard_state()

    assert fake_st.session_state["launch_resume"] is True
    assert fake_st.session_state["active_run"] == active_run
    assert fake_st.session_state["_active_run_restored"] is True
    assert fake_st.session_state["_dashboard_resume_restored"] is True
    assert fake_st.session_state["_dashboard_state_restored"] is True


def test_execute_maintenance_action_clear_results_categories_uses_confirmed_paths(monkeypatch, tmp_path) -> None:
    app = _load_app_module()

    class FakeStreamlit:
        def __init__(self) -> None:
            self.session_state = {"active_run": None}

    fake_st = FakeStreamlit()
    deleted: list[Path] = []
    recreated_root = tmp_path / "results" / "data"

    def _delete(paths, include_related):
        deleted.extend(list(paths))
        return {"removed_count": len(deleted), "errors": []}

    monkeypatch.setattr(app, "st", fake_st)
    monkeypatch.setattr(app, "_workspace_maintenance_block_reason", lambda include_lock_files=True: None)
    monkeypatch.setattr(app, "delete_workspace_paths", _delete)
    monkeypatch.setattr(app, "clear_results_category", lambda category: (_ for _ in ()).throw(AssertionError("unexpected category rescan")))
    monkeypatch.setattr(app, "RESULTS_ROOTS", {"data": recreated_root})

    level, message = app._execute_maintenance_action(
        {
            "action": "clear_results_categories",
            "categories": ["data"],
            "paths": [str(tmp_path / "results" / "data" / "example.csv")],
        }
    )

    assert level == "success"
    assert "Cleared" in message
    assert deleted == [tmp_path / "results" / "data" / "example.csv"]
    assert recreated_root.exists()


def test_execute_maintenance_action_clear_results_categories_empty_review_is_noop(monkeypatch, tmp_path) -> None:
    app = _load_app_module()

    class FakeStreamlit:
        def __init__(self) -> None:
            self.session_state = {"active_run": None}

    recreated_root = tmp_path / "results" / "data"

    monkeypatch.setattr(app, "st", FakeStreamlit())
    monkeypatch.setattr(app, "_workspace_maintenance_block_reason", lambda include_lock_files=True: None)
    monkeypatch.setattr(app, "delete_workspace_paths", lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("empty review must not delete paths")))
    monkeypatch.setattr(app, "clear_results_category", lambda category: (_ for _ in ()).throw(AssertionError("empty review must not rescan category")))
    monkeypatch.setattr(app, "RESULTS_ROOTS", {"data": recreated_root})

    level, message = app._execute_maintenance_action(
        {
            "action": "clear_results_categories",
            "categories": ["data"],
            "paths": [],
        }
    )

    assert level == "success"
    assert "Cleared 0" in message
    assert recreated_root.exists()


def test_execute_maintenance_action_refuses_preserved_workspace_categories(monkeypatch) -> None:
    app = _load_app_module()

    class FakeStreamlit:
        def __init__(self) -> None:
            self.session_state = {"active_run": None}

    monkeypatch.setattr(app, "st", FakeStreamlit())
    monkeypatch.setattr(app, "_workspace_maintenance_block_reason", lambda include_lock_files=True: None)
    monkeypatch.setattr(app, "delete_workspace_paths", lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("unexpected delete")))

    level, message = app._execute_maintenance_action(
        {
            "action": "clear_results_categories",
            "categories": ["dashboard", "quarantine"],
            "paths": [],
        }
    )

    assert level == "error"
    assert "explicit advanced maintenance actions" in message


def test_execute_maintenance_action_reset_dashboard_state_uses_confirmed_paths(monkeypatch, tmp_path) -> None:
    app = _load_app_module()

    class FakeStreamlit:
        def __init__(self) -> None:
            self.session_state = {
                "active_run": {"pid": 123, "runner": "pipeline"},
                "selected_stages": [9],
                "launch_runner_raw": "--example",
                "advanced_stage_9_raw": "--max-extra 1",
                "stage_toggle_9": True,
                "_nav_selected_dashboard_page": "Results",
                "_active_run_restored": True,
                "_dashboard_resume_restored": True,
            }

    captured: list[list[Path]] = []

    def _reset_dashboard_state(*, targets=None):
        captured.append(list(targets or []))
        return {"removed_count": len(captured[-1]), "errors": []}

    monkeypatch.setattr(app, "st", FakeStreamlit())
    monkeypatch.setattr(app, "_workspace_maintenance_block_reason", lambda include_lock_files=True: None)
    monkeypatch.setattr(app, "reset_dashboard_state", _reset_dashboard_state)

    level, message = app._execute_maintenance_action(
        {
            "action": "reset_dashboard_state",
            "paths": [str(tmp_path / "results" / "dashboard" / "state.json")],
        }
    )

    assert level == "success"
    assert "Reset 1 dashboard-state" in message
    assert captured == [[tmp_path / "results" / "dashboard" / "state.json"]]
    assert "selected_stages" not in app.st.session_state
    assert "launch_runner_raw" not in app.st.session_state
    assert "advanced_stage_9_raw" not in app.st.session_state
    assert "stage_toggle_9" not in app.st.session_state
    assert "_nav_selected_dashboard_page" not in app.st.session_state
    assert app.st.session_state["active_run"] is None
    assert app.st.session_state["_active_run_restored"] is False
    assert app.st.session_state["_dashboard_resume_restored"] is False
    assert app.st.session_state["_active_run_status"] == {"pid": None, "running": False}


def test_execute_maintenance_action_clear_quarantine_uses_confirmed_paths(monkeypatch, tmp_path) -> None:
    app = _load_app_module()

    class FakeStreamlit:
        def __init__(self) -> None:
            self.session_state = {"active_run": None}

    captured: list[list[Path]] = []

    def _clear_quarantine(*, targets=None):
        captured.append(list(targets or []))
        return {"removed_count": len(captured[-1]), "errors": []}

    monkeypatch.setattr(app, "st", FakeStreamlit())
    monkeypatch.setattr(app, "_workspace_maintenance_block_reason", lambda include_lock_files=True: None)
    monkeypatch.setattr(app, "clear_quarantine", _clear_quarantine)

    level, message = app._execute_maintenance_action(
        {
            "action": "clear_quarantine",
            "paths": [str(tmp_path / "results" / "quarantine" / "bad.csv")],
        }
    )

    assert level == "success"
    assert "Cleared 1 quarantined" in message
    assert captured == [[tmp_path / "results" / "quarantine" / "bad.csv"]]


def test_execute_maintenance_action_clear_all_uses_confirmed_paths(monkeypatch, tmp_path) -> None:
    app = _load_app_module()

    class FakeStreamlit:
        def __init__(self) -> None:
            self.session_state = {"active_run": None}

    fake_st = FakeStreamlit()
    captured: list[list[Path]] = []

    def _clear_all(*, targets=None):
        captured.append(list(targets or []))
        return {"removed_count": len(captured[-1]), "errors": []}

    monkeypatch.setattr(app, "st", fake_st)
    monkeypatch.setattr(app, "_workspace_maintenance_block_reason", lambda include_lock_files=True: None)
    monkeypatch.setattr(app, "clear_all_results_contents", _clear_all)

    level, message = app._execute_maintenance_action(
        {
            "action": "clear_all_results",
            "paths": [str(tmp_path / "results" / "data" / "example.csv")],
        }
    )

    assert level == "success"
    assert "preserving dashboard state" in message
    assert captured == [[tmp_path / "results" / "data" / "example.csv"]]


def test_execute_maintenance_action_clear_all_empty_review_is_noop(monkeypatch) -> None:
    app = _load_app_module()

    class FakeStreamlit:
        def __init__(self) -> None:
            self.session_state = {"active_run": None}

    captured: list[object] = []

    def _clear_all(*, targets=None):
        captured.append(targets)
        return {"removed_count": len(list(targets or [])), "errors": []}

    monkeypatch.setattr(app, "st", FakeStreamlit())
    monkeypatch.setattr(app, "_workspace_maintenance_block_reason", lambda include_lock_files=True: None)
    monkeypatch.setattr(app, "clear_all_results_contents", _clear_all)

    level, message = app._execute_maintenance_action(
        {
            "action": "clear_all_results",
            "paths": [],
        }
    )

    assert level == "success"
    assert "preserving dashboard state" in message
    assert captured == [[]]


def test_clear_all_results_confirmation_payload_uses_delayed_confirm_metadata() -> None:
    app = _load_app_module()
    target = Path("results/data/example.csv")

    payload = app._clear_all_results_confirmation_payload(
        ["results/data/example.csv", "results/data/example.csv"],
        [target],
    )

    assert payload["action"] == "clear_all_results"
    assert payload["preview_paths"] == ["results/data/example.csv"]
    assert payload["paths"] == [str(target)]
    assert "confirm_phrase" not in payload
    assert "confirm_prompt" not in payload
    assert payload["danger_note"]
