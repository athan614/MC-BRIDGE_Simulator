"""Streamlit smoke tests for the principal dashboard pages and controls."""

from __future__ import annotations

import ast
import importlib
from contextlib import contextmanager
from collections.abc import Callable, Sequence
from io import BytesIO
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any
import zipfile

from analysis.dashboard import workspace
from analysis.dashboard.state_paths import DASHBOARD_STATE_DIR_ENV

TOP_LEVEL_PAGES = ("Overview", "Run setup", "Results", "System map")
RESULTS_PAGES = ("Workspace Manager", "CSV Lab", "Figures", "Logs", "Debug")


def _patch_workspace_roots(monkeypatch, repo_root: Path) -> None:
    results_root = repo_root / "results"
    monkeypatch.setattr(workspace, "PROJECT_ROOT", repo_root)
    monkeypatch.setattr(workspace, "RESULTS_DIR", results_root)
    monkeypatch.setattr(workspace, "DATA_DIR", results_root / "data")
    monkeypatch.setattr(workspace, "FIGURES_DIR", results_root / "figures")
    monkeypatch.setattr(workspace, "TABLES_DIR", results_root / "tables")
    monkeypatch.setattr(workspace, "LOGS_DIR", results_root / "logs")
    monkeypatch.setattr(workspace, "CACHE_DIR", results_root / "cache")
    monkeypatch.setattr(workspace, "DASHBOARD_DIR", results_root / "dashboard")
    monkeypatch.setattr(workspace, "DELETE_STAGING_DIR", results_root / ".dashboard_delete_staging")
    monkeypatch.setattr(workspace, "QUARANTINE_DIR", results_root / "quarantine")
    monkeypatch.setattr(
        workspace,
        "RESULTS_ROOTS",
        {
            "data": workspace.DATA_DIR,
            "figures": workspace.FIGURES_DIR,
            "logs": workspace.LOGS_DIR,
            "cache": workspace.CACHE_DIR,
            "tables": workspace.TABLES_DIR,
            "dashboard": workspace.DASHBOARD_DIR,
            "quarantine": workspace.QUARANTINE_DIR,
        },
    )
    workspace.ensure_results_tree()


def _load_app_module():
    return importlib.import_module("analysis.dashboard.app")


def test_dataset_preview_cache_tracks_file_signature(monkeypatch, tmp_path: Path) -> None:
    app = _load_app_module()
    app.dataset_preview_cache.clear()
    csv_path = tmp_path / "result.csv"
    csv_path.write_text("x\n1\n", encoding="utf-8")
    calls: list[Path] = []

    def fake_preview(path: Path) -> dict[str, object]:
        calls.append(path)
        return {"df": object(), "health": {"status": "healthy"}}

    monkeypatch.setattr(app, "load_dataset_preview", fake_preview)

    app.dataset_preview_cache(str(csv_path), "sig-a")
    app.dataset_preview_cache(str(csv_path), "sig-a")
    app.dataset_preview_cache(str(csv_path), "sig-b")

    assert calls == [csv_path, csv_path]
    app.dataset_preview_cache.clear()


def _isolate_dashboard_state(monkeypatch, tmp_path: Path) -> Path:
    state_dir = tmp_path / "dashboard-state"
    monkeypatch.setenv(DASHBOARD_STATE_DIR_ENV, str(state_dir))
    return state_dir


class _FakeBlock:
    def __enter__(self) -> "_FakeBlock":
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        return False


class _FakeNavigationStreamlit:
    def __init__(self, expected_labels: tuple[str, ...], selected_label: str) -> None:
        self.expected_labels = expected_labels
        self.selected_label = selected_label
        self.session_state: dict[str, Any] = {}
        self.tab_labels: tuple[str, ...] | None = None
        self.selector_labels: tuple[str, ...] | None = None

    def _selector_value(
        self,
        options: Sequence[Any],
        *,
        index: int = 0,
        format_func: Callable[[Any], Any] | None = None,
        default: Any | None = None,
    ) -> Any:
        option_list = tuple(options)
        display_pairs = tuple(
            (
                str(format_func(option)) if format_func is not None else str(option),
                option,
            )
            for option in option_list
        )
        labels = tuple(label for label, _ in display_pairs)
        if labels == self.expected_labels:
            self.selector_labels = labels
            for label, option in display_pairs:
                if label == self.selected_label:
                    return option
        if default is not None:
            return default
        if not option_list:
            return None
        safe_index = min(index, len(option_list) - 1)
        return option_list[safe_index]

    def tabs(self, labels: Sequence[str]):
        self.tab_labels = tuple(str(label) for label in labels)
        return tuple(_FakeBlock() for _ in labels)

    def selectbox(self, label: str, options: Sequence[Any], index: int = 0, format_func=None, **kwargs) -> Any:
        return self._selector_value(options, index=index, format_func=format_func)

    def radio(self, label: str, options: Sequence[Any], index: int = 0, format_func=None, **kwargs) -> Any:
        return self._selector_value(options, index=index, format_func=format_func)

    def segmented_control(self, label: str, options: Sequence[Any], default=None, format_func=None, **kwargs) -> Any:
        return self._selector_value(options, index=0, format_func=format_func, default=default)

    def pills(self, label: str, options: Sequence[Any], default=None, format_func=None, **kwargs) -> Any:
        return self._selector_value(options, index=0, format_func=format_func, default=default)

    def get_option(self, name: str) -> str | None:
        if name == "server.address":
            return "127.0.0.1"
        return None

    def markdown(self, *args, **kwargs) -> None:
        return None

    def caption(self, *args, **kwargs) -> None:
        return None


class _FakeTelemetryStreamlit:
    def __init__(self, active_run: dict[str, Any] | None, clicked: set[str] | None = None) -> None:
        self.session_state: dict[str, Any] = {"active_run": active_run, "auto_refresh": True}
        self.query_params: dict[str, str] = {}
        self.clicked = clicked or set()
        self.fragment_cadences: list[str | None] = []
        self.markdown_calls: list[str] = []
        self.html_calls: list[str] = []
        self.caption_calls: list[str] = []
        self.warning_calls: list[str] = []
        self.button_calls: list[tuple[str, dict[str, Any]]] = []
        self.expander_calls: list[tuple[str, dict[str, Any]]] = []
        self.code_calls: list[str] = []

    def fragment(self, *, run_every=None):
        self.fragment_cadences.append(run_every)
        return lambda fn: fn

    def markdown(self, body: str, *args, **kwargs) -> None:
        self.markdown_calls.append(str(body))

    def html(self, body: str, *args, **kwargs) -> None:
        self.html_calls.append(str(body))

    def success(self, *args, **kwargs) -> None:
        return None

    def info(self, *args, **kwargs) -> None:
        return None

    def warning(self, message: str, *args, **kwargs) -> None:
        self.warning_calls.append(str(message))

    def caption(self, body: str, *args, **kwargs) -> None:
        self.caption_calls.append(str(body))

    def divider(self, *args, **kwargs) -> None:
        return None

    def code(self, body: str, *args, **kwargs) -> None:
        self.code_calls.append(str(body))

    def columns(self, spec, *args, **kwargs):
        count = spec if isinstance(spec, int) else len(spec)
        return [_FakeBlock() for _ in range(count)]

    def container(self, *args, **kwargs):
        return _FakeBlock()

    def expander(self, label: str, *args, **kwargs):
        self.expander_calls.append((str(label), dict(kwargs)))
        return _FakeBlock()

    def button(self, label: str, *args, **kwargs) -> bool:
        self.button_calls.append((str(label), dict(kwargs)))
        key = str(kwargs.get("key") or label)
        clicked = key in self.clicked or str(label) in self.clicked
        if clicked and callable(kwargs.get("on_click")):
            callback_args = kwargs.get("args") or ()
            callback_kwargs = kwargs.get("kwargs") or {}
            kwargs["on_click"](*callback_args, **callback_kwargs)
        return clicked


class _FakeSidebarStreamlit:
    def __init__(self, active_run: dict[str, Any] | None) -> None:
        self.session_state: dict[str, Any] = {
            "active_run": active_run,
            "_active_run_restored": False,
            "auto_refresh": True,
        }
        self.fragment_cadences: list[str | None] = []

    def fragment(self, *, run_every=None):
        self.fragment_cadences.append(run_every)
        return lambda fn: fn

    def caption(self, *args, **kwargs) -> None:
        return None

    def success(self, *args, **kwargs) -> None:
        return None

    def info(self, *args, **kwargs) -> None:
        return None

    def code(self, *args, **kwargs) -> None:
        return None


class _FakePresetStreamlit:
    def __init__(self, clicked: set[str] | None = None, session_state: dict[str, Any] | None = None) -> None:
        self.clicked = clicked or set()
        self.session_state = session_state if session_state is not None else {}
        self.warnings: list[str] = []

    def markdown(self, *args, **kwargs) -> None:
        return None

    def caption(self, *args, **kwargs) -> None:
        return None

    def info(self, *args, **kwargs) -> None:
        return None

    def warning(self, message, *args, **kwargs) -> None:
        self.warnings.append(str(message))

    def columns(self, spec, *args, **kwargs):
        count = spec if isinstance(spec, int) else len(spec)
        return [_FakeBlock() for _ in range(count)]

    def text_input(self, *args, **kwargs) -> str:
        return str(self.session_state.get(str(kwargs.get("key")), ""))

    def selectbox(self, label, options, index=0, **kwargs):
        option_list = list(options)
        return option_list[index] if option_list else None

    def button(self, label, *args, **kwargs) -> bool:
        return str(label) in self.clicked

    def rerun(self) -> None:
        raise RuntimeError("rerun")


def _assert_navigation_contract(
    fake_st: _FakeNavigationStreamlit,
    render_calls: list[str],
    *,
    expected_labels: tuple[str, ...],
    selected_label: str,
) -> None:
    observed_labels = fake_st.selector_labels or fake_st.tab_labels

    assert observed_labels == expected_labels
    if fake_st.selector_labels is not None:
        assert render_calls == [selected_label]
    else:
        assert render_calls == list(expected_labels)


def test_dashboard_main_navigation_exposes_expected_pages_and_supports_lazy_selector_rendering(
    monkeypatch, tmp_path
) -> None:
    _isolate_dashboard_state(monkeypatch, tmp_path)
    app = _load_app_module()
    render_calls: list[str] = []
    fake_st = _FakeNavigationStreamlit(TOP_LEVEL_PAGES, selected_label="Results")

    monkeypatch.setattr(app, "st", fake_st)
    monkeypatch.setattr(app, "_init_state", lambda: None)
    monkeypatch.setattr(app, "_sync_theme_mode", lambda: None)
    monkeypatch.setattr(app, "_maybe_show_resume_toast", lambda: None)
    monkeypatch.setattr(app, "sidebar_snapshot_cache", lambda: {"project_root": app.PROJECT_ROOT, "counts": {}})
    monkeypatch.setattr(app, "snapshot_cache", lambda: {"counts": {}, "recent_artifacts": [], "stages": [], "config_highlights": []})
    monkeypatch.setattr(app, "workbench_snapshot_cache", lambda: {"stages": [], "config": {}})
    monkeypatch.setattr(app, "system_map_snapshot_cache", lambda: {"counts": {}, "services": [], "physics": [], "stages": []})
    monkeypatch.setattr(app, "_render_sidebar", lambda snapshot: None)
    monkeypatch.setattr(app, "_render_overview", lambda snapshot: render_calls.append("Overview"))
    monkeypatch.setattr(app, "_render_workbench", lambda snapshot: render_calls.append("Run setup"))
    monkeypatch.setattr(app, "_render_results", lambda: render_calls.append("Results"))
    monkeypatch.setattr(app, "_render_modularity", lambda snapshot: render_calls.append("System map"))
    monkeypatch.setattr(app, "_collect_persistable_ui_state", lambda: {})
    monkeypatch.setattr(app, "_active_run_for_persistence", lambda: None)
    monkeypatch.setattr(app, "persist_dashboard_ui_state", lambda *args, **kwargs: None)

    app.main()

    _assert_navigation_contract(
        fake_st,
        render_calls,
        expected_labels=TOP_LEVEL_PAGES,
        selected_label="Results",
    )


def test_overview_vitals_treats_incomplete_stage_as_warning(monkeypatch) -> None:
    app = _load_app_module()
    fake_st = SimpleNamespace(session_state={"selected_stages": [2]})
    incomplete_stage = SimpleNamespace(stage_id=2, status="incomplete")

    monkeypatch.setattr(app, "st", fake_st)
    monkeypatch.setattr(app, "_active_run_is_live", lambda active_run: False)
    monkeypatch.setattr(app, "_progress_state_for_run", lambda active_run: object())
    monkeypatch.setattr(app, "stage_statuses", lambda progress, stage_ids, running: [incomplete_stage])
    monkeypatch.setattr(app, "current_stage", lambda stage_models: incomplete_stage)
    monkeypatch.setattr(app, "active_results_locks", lambda limit=50: [])
    monkeypatch.setattr(app, "stale_results_locks", lambda stale_after_minutes=30.0: [])

    vitals = app._overview_vitals({"counts": {}, "recent_artifacts": []}, {"stage_ids": (2,)})

    assert vitals[0]["detail"] == "Incomplete"
    assert vitals[0]["tone"] == "warn"


def test_file_signature_handles_disappearing_file(monkeypatch, tmp_path) -> None:
    app = _load_app_module()
    candidate = tmp_path / "progress.json"
    candidate.write_text("{}", encoding="utf-8")

    monkeypatch.setattr(app.Path, "stat", lambda self: (_ for _ in ()).throw(FileNotFoundError("gone")))

    assert app._file_signature(candidate) == (str(candidate), 0, 0)


def test_active_run_results_path_rejects_paths_outside_results(monkeypatch, tmp_path) -> None:
    app = _load_app_module()
    results_root = tmp_path / "results"
    inside = results_root / "logs" / "dashboard" / "run.log"
    outside = tmp_path / "secret.log"
    inside.parent.mkdir(parents=True)
    inside.write_text("inside", encoding="utf-8")
    outside.write_text("outside", encoding="utf-8")
    monkeypatch.setattr(app, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(app, "RESULTS_DIR", results_root)

    assert app._active_run_results_path({"log_path": str(inside)}, "log_path") == inside.resolve(strict=False)
    assert app._active_run_results_path({"log_path": str(outside)}, "log_path") is None


def test_maintenance_confirmation_delay_is_payload_scoped() -> None:
    app = _load_app_module()
    session_state: dict[str, Any] = {}
    payload = {
        "action": "delete_paths",
        "title": "Delete",
        "summary": "Delete selected artefact.",
        "preview_paths": ["results/data/a.csv"],
        "paths": ["results/data/a.csv"],
    }

    assert app._maintenance_confirmation_remaining(payload, session_state, now=10.0) == 3.0
    assert app._maintenance_confirmation_remaining(payload, session_state, now=12.0) == 1.0
    assert app._maintenance_confirmation_remaining(payload, session_state, now=13.0) == 0.0

    changed_payload = {**payload, "paths": ["results/data/b.csv"]}
    assert app._maintenance_confirmation_remaining(changed_payload, session_state, now=13.0) == 3.0


def test_clean_scope_confirmation_delay_is_payload_scoped() -> None:
    app = _load_app_module()
    session_state: dict[str, Any] = {}
    payload = {
        "spec": "demo",
        "plan": {"all_targets": ["results/data/a.csv"]},
    }

    assert app._clean_confirmation_remaining(payload, session_state, now=10.0) == 3.0
    assert app._clean_confirmation_remaining(payload, session_state, now=12.0) == 1.0
    assert app._clean_confirmation_remaining(payload, session_state, now=13.0) == 0.0

    changed_payload = {**payload, "plan": {"all_targets": ["results/data/b.csv"]}}
    assert app._clean_confirmation_remaining(changed_payload, session_state, now=13.0) == 3.0


def test_stop_run_confirmation_delay_is_payload_scoped() -> None:
    app = _load_app_module()
    session_state: dict[str, Any] = {}
    payload = {
        "active_run": {
            "pid": 123,
            "launch_id": "run-a",
            "runner": "pipeline",
            "process_create_time": 10.0,
        },
        "requested_at": 20.0,
    }

    assert app._stop_run_confirmation_remaining(payload, session_state, now=10.0) == 3.0
    assert app._stop_run_confirmation_remaining(payload, session_state, now=12.0) == 1.0
    assert app._stop_run_confirmation_remaining(payload, session_state, now=13.0) == 0.0

    changed_payload = {
        **payload,
        "active_run": {**payload["active_run"], "pid": 456, "launch_id": "run-b"},
    }
    assert app._stop_run_confirmation_remaining(changed_payload, session_state, now=13.0) == 3.0


def test_custom_config_external_path_requires_trusted_context(monkeypatch, tmp_path: Path) -> None:
    app = _load_app_module()
    external_config = tmp_path / "external.yaml"
    external_config.write_text(Path("config/default.yaml").read_text(encoding="utf-8"), encoding="utf-8")
    monkeypatch.setattr(app, "_server_address_is_loopback", lambda: False)
    monkeypatch.delenv(app.EXTERNAL_CONFIG_PATHS_ENV, raising=False)

    try:
        app._load_custom_config_payload(str(external_config))
    except ValueError as exc:
        assert "External config paths are disabled" in str(exc)
    else:
        raise AssertionError("external config path should be blocked for non-loopback dashboard binds")

    monkeypatch.setenv(app.EXTERNAL_CONFIG_PATHS_ENV, "1")
    resolved, payload = app._load_custom_config_payload(str(external_config))

    assert resolved == external_config
    assert payload["pipeline"]["modulation"] == "Hybrid"


def test_custom_config_external_path_allowed_on_loopback(monkeypatch, tmp_path: Path) -> None:
    app = _load_app_module()
    external_config = tmp_path / "external.yaml"
    external_config.write_text(Path("config/default.yaml").read_text(encoding="utf-8"), encoding="utf-8")
    monkeypatch.setattr(app, "_server_address_is_loopback", lambda: True)
    monkeypatch.delenv(app.EXTERNAL_CONFIG_PATHS_ENV, raising=False)

    resolved, payload = app._load_custom_config_payload(str(external_config))

    assert resolved == external_config
    assert payload["pipeline"]["modulation"] == "Hybrid"


def test_collect_persistable_ui_state_compacts_large_free_form_fields(monkeypatch, tmp_path: Path) -> None:
    app = _load_app_module()
    large_config = Path("config/default.yaml").read_text(encoding="utf-8") + "\n# " + ("x" * 60_000)

    class FakeStreamlit:
        def __init__(self) -> None:
            self.session_state = {
                "selected_dashboard_page": "Run setup",
                "selected_results_page": "Logs",
                "launch_config_mode": "Edited YAML",
                "launch_config_text": large_config,
                "launch_runner_raw": "--flag " + ("x" * 25_000),
            }

    fake_st = FakeStreamlit()
    monkeypatch.setattr(app, "st", fake_st)
    monkeypatch.setattr(app, "CONFIG_OVERRIDE_DIR", tmp_path / "configs")

    payload = app._collect_persistable_ui_state()

    assert payload["selected_dashboard_page"] == "Run setup"
    assert payload["selected_results_page"] == "Logs"
    assert payload["launch_config_mode"] == "Custom path"
    assert Path(payload["launch_config_path"]).exists()
    assert "launch_config_text" not in payload
    assert "launch_runner_raw" not in payload


def test_workspace_relative_path_from_state_rejects_results_prefix_sibling(monkeypatch, tmp_path: Path) -> None:
    app = _load_app_module()
    results_root = tmp_path / "results"
    sibling = tmp_path / "results_backup"
    results_root.mkdir()
    sibling.mkdir()
    monkeypatch.setattr(app, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(app, "RESULTS_DIR", results_root)

    assert app._workspace_relative_path_from_state("results_backup", expect_dir=True) == "results"


def test_workbench_renders_workspace_notice(monkeypatch) -> None:
    app = _load_app_module()
    calls: list[str] = []

    class FakeStreamlit:
        def __init__(self) -> None:
            self.session_state = {"workspace_notice": {"level": "info", "message": "Saved preset."}}

        def markdown(self, *args, **kwargs) -> None:
            return None

        def caption(self, *args, **kwargs) -> None:
            return None

        def info(self, message: str, *args, **kwargs) -> None:
            calls.append(message)

        def expander(self, *args, **kwargs):
            return _FakeBlock()

        def code(self, *args, **kwargs) -> None:
            return None

    fake_st = FakeStreamlit()
    monkeypatch.setattr(app, "st", fake_st)
    monkeypatch.setattr(app, "_render_workbench_actions", lambda: None)
    monkeypatch.setattr(app, "_render_recipe_bar", lambda scope: None)
    monkeypatch.setattr(app, "_consume_pending_ui_preset_state", lambda: None)
    monkeypatch.setattr(app, "_consume_pending_ui_state_updates", lambda: None)
    monkeypatch.setattr(app, "_build_launch_spec", lambda snapshot: (None, "stop after notice"))
    monkeypatch.setattr(app, "_render_user_preset_bar", lambda *args, **kwargs: None)
    monkeypatch.setattr(app, "_capture_ui_preset_state", lambda: {})
    monkeypatch.setattr(app, "_render_run_panel", lambda spec, error_message: None)
    monkeypatch.setattr(app, "load_default_config_text", lambda: "config: true\n")

    app._render_workbench({"stages": [], "config": {}})

    assert calls == ["Saved preset."]
    assert fake_st.session_state["workspace_notice"] is None


def test_results_browser_navigation_exposes_expected_sections_and_supports_lazy_selector_rendering(monkeypatch) -> None:
    app = _load_app_module()
    render_calls: list[str] = []
    fake_st = _FakeNavigationStreamlit(RESULTS_PAGES, selected_label="Workspace Manager")

    monkeypatch.setattr(app, "st", fake_st)
    monkeypatch.setattr(app, "_render_workspace_manager", lambda: render_calls.append("Workspace Manager"))
    monkeypatch.setattr(app, "_render_dataset_explorer", lambda: render_calls.append("CSV Lab"))
    monkeypatch.setattr(app, "_render_figure_explorer", lambda: render_calls.append("Figures"))
    monkeypatch.setattr(app, "_render_log_explorer", lambda: render_calls.append("Logs"))
    monkeypatch.setattr(app, "_render_debug_panel", lambda: render_calls.append("Debug"))

    app._render_results()

    _assert_navigation_contract(
        fake_st,
        render_calls,
        expected_labels=RESULTS_PAGES,
        selected_label="Workspace Manager",
    )


class _WidgetAlreadyInstantiatedError(Exception):
    """Stand-in for the error Streamlit raises when a widget-bound key is written too late."""


class _WidgetGuardedSessionState(dict):
    """Session state that refuses writes to keys whose widget already exists in this run."""

    def __init__(self) -> None:
        super().__init__()
        self.instantiated_widget_keys: set[str] = set()

    def __setitem__(self, key: str, value: Any) -> None:
        if key in self.instantiated_widget_keys:
            raise _WidgetAlreadyInstantiatedError(key)
        super().__setitem__(key, value)

    def instantiate(self, key: Any, value: Any) -> None:
        if key is None:
            return
        super().__setitem__(str(key), value)
        self.instantiated_widget_keys.add(str(key))


class _FakeWidgetGuardedNavigationStreamlit(_FakeNavigationStreamlit):
    def __init__(self, expected_labels: tuple[str, ...], selected_label: str) -> None:
        super().__init__(expected_labels, selected_label)
        self.session_state = _WidgetGuardedSessionState()

    def radio(self, label: str, options: Sequence[Any], index: int = 0, format_func=None, **kwargs) -> Any:
        value = super().radio(label, options, index=index, format_func=format_func, **kwargs)
        self.session_state.instantiate(kwargs.get("key"), value)
        return value

    def segmented_control(self, label: str, options: Sequence[Any], default=None, format_func=None, **kwargs) -> Any:
        value = super().segmented_control(label, options, default=default, format_func=format_func, **kwargs)
        self.session_state.instantiate(kwargs.get("key"), value)
        return value


def test_main_navigation_does_not_write_page_selector_key_after_it_is_rendered(monkeypatch, tmp_path) -> None:
    _isolate_dashboard_state(monkeypatch, tmp_path)
    app = _load_app_module()
    render_calls: list[str] = []
    fake_st = _FakeWidgetGuardedNavigationStreamlit(TOP_LEVEL_PAGES, selected_label="Results")

    monkeypatch.setattr(app, "st", fake_st)
    monkeypatch.setattr(app, "_init_state", lambda: None)
    monkeypatch.setattr(app, "_sync_theme_mode", lambda: None)
    monkeypatch.setattr(app, "_maybe_show_resume_toast", lambda: None)
    monkeypatch.setattr(app, "sidebar_snapshot_cache", lambda: {"project_root": app.PROJECT_ROOT, "counts": {}})
    monkeypatch.setattr(app, "_render_sidebar", lambda snapshot: None)
    monkeypatch.setattr(app, "_render_overview", lambda snapshot: render_calls.append("Overview"))
    monkeypatch.setattr(app, "_render_workbench", lambda snapshot: render_calls.append("Run setup"))
    monkeypatch.setattr(app, "_render_results", lambda: render_calls.append("Results"))
    monkeypatch.setattr(app, "_render_modularity", lambda snapshot: render_calls.append("System map"))
    monkeypatch.setattr(app, "_collect_persistable_ui_state", lambda: {})
    monkeypatch.setattr(app, "_active_run_for_persistence", lambda: None)
    monkeypatch.setattr(app, "persist_dashboard_ui_state", lambda *args, **kwargs: None)

    app.main()

    assert render_calls == ["Results"]
    assert "selected_dashboard_page" in fake_st.session_state.instantiated_widget_keys
    assert fake_st.session_state["selected_dashboard_page"] == "Results"
    assert fake_st.session_state["_nav_selected_dashboard_page"] == "Results"
    assert fake_st.session_state["_last_dashboard_page"] == "Results"


def test_results_navigation_does_not_write_section_selector_key_after_it_is_rendered(monkeypatch) -> None:
    app = _load_app_module()
    render_calls: list[str] = []
    fake_st = _FakeWidgetGuardedNavigationStreamlit(RESULTS_PAGES, selected_label="Logs")

    monkeypatch.setattr(app, "st", fake_st)
    monkeypatch.setattr(app, "_render_workspace_manager", lambda: render_calls.append("Workspace Manager"))
    monkeypatch.setattr(app, "_render_dataset_explorer", lambda: render_calls.append("CSV Lab"))
    monkeypatch.setattr(app, "_render_figure_explorer", lambda: render_calls.append("Figures"))
    monkeypatch.setattr(app, "_render_log_explorer", lambda: render_calls.append("Logs"))
    monkeypatch.setattr(app, "_render_debug_panel", lambda: render_calls.append("Debug"))

    app._render_results()

    assert render_calls == ["Logs"]
    assert "selected_results_page" in fake_st.session_state.instantiated_widget_keys
    assert fake_st.session_state["selected_results_page"] == "Logs"
    assert fake_st.session_state["_nav_selected_results_page"] == "Logs"


def test_remember_navigation_state_updates_widget_key_only_before_render(monkeypatch) -> None:
    app = _load_app_module()
    fake_st = SimpleNamespace(session_state=_WidgetGuardedSessionState())
    monkeypatch.setattr(app, "st", fake_st)

    assert app._remember_navigation_state("selected_dashboard_page", "Results", TOP_LEVEL_PAGES, "Overview") == "Results"
    assert fake_st.session_state["selected_dashboard_page"] == "Results"

    fake_st.session_state.instantiate("selected_dashboard_page", None)
    assert (
        app._remember_navigation_state(
            "selected_dashboard_page",
            "bogus",
            TOP_LEVEL_PAGES,
            "Overview",
            widget_rendered=True,
        )
        == "Overview"
    )
    assert fake_st.session_state["_nav_selected_dashboard_page"] == "Overview"
    assert fake_st.session_state["selected_dashboard_page"] is None


def test_figure_explorer_reports_no_matches_after_filters(monkeypatch, tmp_path: Path) -> None:
    app = _load_app_module()
    info_messages: list[str] = []

    class FakeStreamlit:
        def selectbox(self, label, options, index=0, format_func=None, **kwargs):
            return list(options)[index]

        def text_input(self, *args, **kwargs) -> str:
            return "absent-token"

        def info(self, message: str, *args, **kwargs) -> None:
            info_messages.append(message)

        def markdown(self, *args, **kwargs) -> None:
            raise AssertionError("gallery headings should not render for an empty filtered result")

        def slider(self, *args, **kwargs):
            raise AssertionError("raster slider should not render for an empty filtered result")

        def dataframe(self, *args, **kwargs) -> None:
            raise AssertionError("vector table should not render for an empty filtered result")

    figure_path = tmp_path / "fig_guard.png"
    figure_path.write_bytes(b"not-used")
    monkeypatch.setattr(app, "st", FakeStreamlit())
    monkeypatch.setattr(
        app,
        "figure_catalog",
        lambda: (
            [
                {
                    "path": figure_path,
                    "relative_path": "results/figures/fig_guard.png",
                    "stage_id": 5,
                    "modified_label": "today",
                    "size_label": "1 B",
                }
            ],
            [],
        ),
    )

    app._render_figure_explorer()

    assert info_messages == ["No figures match the current filters."]


def test_active_run_refresh_interval_requires_auto_refresh_and_live_process(monkeypatch) -> None:
    app = _load_app_module()

    class FakeStreamlit:
        def __init__(self) -> None:
            self.session_state = {"auto_refresh": True}

    fake_st = FakeStreamlit()
    monkeypatch.setattr(app, "st", fake_st)
    monkeypatch.setattr(app, "active_run_is_running", lambda active_run: active_run.get("pid") == 123)

    assert app._active_run_refresh_interval({"pid": 123}) == app.LIVE_MONITOR_INTERVAL

    fake_st.session_state["auto_refresh"] = False
    assert app._active_run_refresh_interval({"pid": 123}) is None

    fake_st.session_state["auto_refresh"] = True
    assert app._active_run_refresh_interval({"pid": 999}) is None
    assert app._active_run_refresh_interval(None) is None


def test_active_run_refresh_interval_supports_surface_specific_cadence(monkeypatch) -> None:
    app = _load_app_module()

    class FakeStreamlit:
        def __init__(self) -> None:
            self.session_state = {"auto_refresh": True}

    monkeypatch.setattr(app, "st", FakeStreamlit())
    monkeypatch.setattr(app, "active_run_is_running", lambda active_run: True)

    assert app._active_run_refresh_interval({"pid": 123}) == app.LIVE_MONITOR_INTERVAL
    assert app._active_run_refresh_interval({"pid": 123}, cadence=app.SIDEBAR_MONITOR_INTERVAL) == app.SIDEBAR_MONITOR_INTERVAL


def test_render_live_telemetry_splits_fast_and_slow_sections(monkeypatch) -> None:
    app = _load_app_module()
    active_run = {"pid": 123, "launch_id": "run-123"}
    fake_st = _FakeTelemetryStreamlit(active_run)
    calls: list[str] = []

    monkeypatch.setattr(app, "st", fake_st)
    monkeypatch.setattr(app, "active_run_is_running", lambda active_run: True)
    monkeypatch.setattr(app, "_render_live_telemetry_fast_section", lambda run: calls.append("fast"))
    monkeypatch.setattr(app, "_render_live_telemetry_slow_section", lambda run: calls.append("slow"))

    app._render_live_telemetry(active_run)

    assert calls == ["fast", "slow"]
    assert fake_st.fragment_cadences == [app.LIVE_MONITOR_INTERVAL, app.SLOW_TELEMETRY_INTERVAL]


def test_live_telemetry_slow_section_collapses_outputs_and_log_tail(monkeypatch) -> None:
    app = _load_app_module()
    active_run = {"pid": 123, "launch_id": "run-123", "started_at": 100.0}
    fake_st = _FakeTelemetryStreamlit(active_run)
    progress = SimpleNamespace(started_at=100.0)

    monkeypatch.setattr(app, "st", fake_st)
    monkeypatch.setattr(app, "_progress_state_for_run", lambda run: progress)
    monkeypatch.setattr(app, "_cached_recent_results", lambda started_at: {"Data": [], "Figures": []})
    monkeypatch.setattr(app, "_live_log_tail", lambda run: "tail")

    app._render_live_telemetry_slow_section(active_run)

    assert ("New outputs from this run", {"expanded": False}) in fake_st.expander_calls
    assert ("Log tail", {"expanded": False}) in fake_st.expander_calls
    assert fake_st.code_calls == ["tail"]


def test_live_telemetry_slow_section_expands_log_tail_on_error_markers(monkeypatch) -> None:
    app = _load_app_module()
    active_run = {"pid": 123, "launch_id": "run-123", "started_at": 100.0}
    fake_st = _FakeTelemetryStreamlit(active_run)
    progress = SimpleNamespace(started_at=100.0)

    monkeypatch.setattr(app, "st", fake_st)
    monkeypatch.setattr(app, "_progress_state_for_run", lambda run: progress)
    monkeypatch.setattr(app, "_cached_recent_results", lambda started_at: {"Data": [], "Figures": []})
    monkeypatch.setattr(app, "_live_log_tail", lambda run: "Traceback (most recent call last):")

    app._render_live_telemetry_slow_section(active_run)

    assert ("Log tail", {"expanded": True}) in fake_st.expander_calls
    assert "error markers" in " ".join(fake_st.warning_calls)


def test_render_run_panel_keeps_live_telemetry_when_launch_spec_missing(monkeypatch) -> None:
    app = _load_app_module()
    active_run = {"pid": 123, "launch_id": "run-123", "stage_ids": (1,)}
    fake_st = _FakeTelemetryStreamlit(active_run)
    warning_calls: list[str] = []
    telemetry_calls: list[dict[str, Any] | None] = []

    fake_st.warning = lambda message, *args, **kwargs: warning_calls.append(str(message))
    monkeypatch.setattr(app, "st", fake_st)
    monkeypatch.setattr(app, "_panel_section", lambda *args, **kwargs: _FakeBlock())
    monkeypatch.setattr(app, "_current_active_run", lambda: active_run)
    monkeypatch.setattr(app, "_active_run_is_live", lambda run: run is active_run)
    monkeypatch.setattr(app, "_render_live_telemetry", lambda run: telemetry_calls.append(run))

    app._render_run_panel(None, None)

    assert warning_calls == ["Select at least one stage and one modulation mode to assemble a runnable command."]
    assert telemetry_calls == [active_run]


def test_render_run_panel_keeps_live_telemetry_when_launch_spec_has_error(monkeypatch) -> None:
    app = _load_app_module()
    active_run = {"pid": 123, "launch_id": "run-123", "stage_ids": (1,)}
    fake_st = _FakeTelemetryStreamlit(active_run)
    error_calls: list[str] = []
    telemetry_calls: list[dict[str, Any] | None] = []

    fake_st.error = lambda message, *args, **kwargs: error_calls.append(str(message))
    monkeypatch.setattr(app, "st", fake_st)
    monkeypatch.setattr(app, "_panel_section", lambda *args, **kwargs: _FakeBlock())
    monkeypatch.setattr(app, "_current_active_run", lambda: active_run)
    monkeypatch.setattr(app, "_active_run_is_live", lambda run: run is active_run)
    monkeypatch.setattr(app, "_render_live_telemetry", lambda run: telemetry_calls.append(run))

    app._render_run_panel(None, "invalid launch config")

    assert error_calls == ["invalid launch config"]
    assert telemetry_calls == [active_run]


def test_render_live_telemetry_keeps_completed_session_run_when_argument_none(monkeypatch) -> None:
    app = _load_app_module()
    completed_run = {"pid": 123, "launch_id": "run-123"}
    fake_st = _FakeTelemetryStreamlit(completed_run)
    calls: list[str] = []

    monkeypatch.setattr(app, "st", fake_st)
    monkeypatch.setattr(app, "active_run_is_running", lambda active_run: False)
    monkeypatch.setattr(app, "_render_live_telemetry_fast_section", lambda run: calls.append("fast"))
    monkeypatch.setattr(app, "_render_live_telemetry_slow_section", lambda run: calls.append("slow"))

    app._render_live_telemetry(None)

    assert calls == ["fast", "slow"]
    assert fake_st.fragment_cadences == [None, None]


def test_live_duration_ticker_html_updates_once_per_second() -> None:
    app = _load_app_module()

    html = app._live_duration_ticker_html((("timer-a", 10.0),))

    assert '"id": "timer-a"' in html
    assert "window.parent" in html
    assert "setInterval(tick, 1000)" in html


def test_render_live_telemetry_fast_section_ticks_elapsed_metric(monkeypatch) -> None:
    app = _load_app_module()
    active_run = {"pid": 123, "launch_id": "run-123", "started_at": 100.0}
    fake_st = _FakeTelemetryStreamlit(active_run)

    monkeypatch.setattr(app, "st", fake_st)
    monkeypatch.setattr(app, "_active_run_is_live", lambda run: True)
    monkeypatch.setattr(app, "_track_active_run_transition", lambda run, running: None)
    monkeypatch.setattr(app, "_render_cockpit", lambda *args, **kwargs: None)
    monkeypatch.setattr(app.time, "time", lambda: 103.0)

    app._render_live_telemetry_fast_section(active_run)

    metric_markup = "".join(fake_st.markdown_calls)
    ticker_markup = "".join(fake_st.html_calls)
    assert "Elapsed" in metric_markup
    assert 'id="mcvd-duration-timer-' in metric_markup
    assert "setInterval(tick, 1000)" in ticker_markup
    assert "clock values update every second" in "".join(fake_st.caption_calls)


def test_global_run_monitor_can_hide_stop_button(monkeypatch) -> None:
    app = _load_app_module()
    active_run = {"pid": 123, "launch_id": "run-123", "stage_ids": (1,), "started_at": 100.0}
    fake_st = _FakeTelemetryStreamlit(active_run)
    progress = SimpleNamespace(
        status_mode="CSK",
        status_sweep="SER",
        event_count=4,
        last_timestamp=100.0,
        started_at=100.0,
        stopped_at=None,
        workers={},
        tasks={},
        completion_summary=None,
    )
    stage = SimpleNamespace(
        stage_id=1,
        title="SER vs Nm",
        status="running",
        progress=0.5,
        subtitle="1 task",
        tasks=[],
    )

    monkeypatch.setattr(app, "st", fake_st)
    monkeypatch.setattr(app, "_active_run_is_live", lambda run: True)
    monkeypatch.setattr(app, "_progress_state_for_run", lambda run: progress)
    monkeypatch.setattr(app, "stage_statuses", lambda progress, stage_ids, running: [stage])
    monkeypatch.setattr(app.time, "time", lambda: 103.0)

    app._render_global_run_monitor(active_run, show_stop=False)

    assert all(label != "Stop run" for label, _ in fake_st.button_calls)


def test_render_cockpit_ticks_since_last_event_metric(monkeypatch) -> None:
    app = _load_app_module()
    fake_st = _FakeTelemetryStreamlit({"pid": 123, "launch_id": "run-123"})
    active_run = {"pid": 123, "launch_id": "run-123", "stage_ids": (1,)}
    progress = SimpleNamespace(
        status_mode="CSK",
        status_sweep="SER",
        event_count=4,
        last_timestamp=100.0,
        workers={},
    )
    stage = SimpleNamespace(stage_id=1, title="Simulate")

    monkeypatch.setattr(app, "st", fake_st)
    monkeypatch.setattr(app, "stage_statuses", lambda progress, stage_ids, running: [stage])
    monkeypatch.setattr(app, "current_stage", lambda stage_models: stage)
    monkeypatch.setattr(app, "flowchart_html", lambda selected_stage: "<div>flow</div>")
    monkeypatch.setattr(app, "active_tasks", lambda progress, limit=10: [])
    monkeypatch.setattr(app.time, "time", lambda: 103.0)

    app._render_cockpit(active_run, progress=progress, running=True)

    cockpit_markup = "".join(fake_st.markdown_calls)
    ticker_markup = "".join(fake_st.html_calls)
    assert "Since last event" in cockpit_markup
    assert 'id="mcvd-duration-timer-' in cockpit_markup
    assert "setInterval(tick, 1000)" in ticker_markup


def test_render_cockpit_stage_block_click_pins_selected_stage(monkeypatch) -> None:
    app = _load_app_module()
    active_run = {"pid": 123, "launch_id": "run-123", "stage_ids": (1, 2)}
    click_key = app._cockpit_stage_card_button_key(active_run, 1)
    fake_st = _FakeTelemetryStreamlit(active_run, clicked={click_key})

    stage1_task = SimpleNamespace(
        key_id="stage-1-task",
        label="SER vs Nm",
        kind="sweep",
        completed=5,
        total=10,
        progress=0.5,
        updated_at=20.0,
        status="running",
    )
    stage2_task = SimpleNamespace(
        key_id="stage-2-task",
        label="LoD vs distance",
        kind="sweep",
        completed=2,
        total=10,
        progress=0.2,
        updated_at=30.0,
        status="running",
    )
    stage1 = SimpleNamespace(
        stage_id=1,
        title="SER vs Nm",
        status="running",
        progress=0.5,
        subtitle="1 task",
        tasks=[stage1_task],
    )
    stage2 = SimpleNamespace(
        stage_id=2,
        title="LoD vs Distance",
        status="running",
        progress=0.2,
        subtitle="1 task",
        tasks=[stage2_task],
    )
    progress = SimpleNamespace(
        status_mode="Hybrid",
        status_sweep="LoD",
        event_count=4,
        last_timestamp=None,
        workers={},
        tasks={"stage-1-task": stage1_task, "stage-2-task": stage2_task},
    )
    rendered_flowcharts: list[int] = []

    def fake_flowchart(selected_stage):
        rendered_flowcharts.append(int(selected_stage.stage_id))
        return f"<div>flow-{selected_stage.stage_id}</div>"

    monkeypatch.setattr(app, "st", fake_st)
    monkeypatch.setattr(app, "stage_statuses", lambda progress, stage_ids, running: [stage1, stage2])
    monkeypatch.setattr(app, "current_stage", lambda stage_models: stage2)
    monkeypatch.setattr(app, "flowchart_html", fake_flowchart)

    app._render_cockpit(active_run, progress=progress, running=True)

    cockpit_markup = "".join(fake_st.markdown_calls)
    assert rendered_flowcharts == [1]
    assert "Show stage 01" not in cockpit_markup
    assert not any(label.startswith("Show stage") for label, _ in fake_st.button_calls)
    assert "mcvd-cockpit-stage-link" not in cockpit_markup
    assert 'class="mcvd-cockpit-summary is-running"' in cockpit_markup
    assert "Overall progress" in cockpit_markup
    assert "35%" in cockpit_markup
    assert 'class="mcvd-cockpit-stage-progress-list"' in cockpit_markup
    assert 'class="mcvd-cockpit-stage-progress-row is-running"' in cockpit_markup
    assert "01 SER vs Nm" in cockpit_markup
    assert "02A LoD vs Distance" in cockpit_markup
    assert "st-key-cockpit-stage-card-1-" in cockpit_markup
    assert "st-key-cockpit-stage-card-2-" in cockpit_markup
    assert '--mcvd-stage-state-label: "RUNNING";' in cockpit_markup
    assert '--mcvd-stage-progress-label: "50%";' in cockpit_markup
    assert "--mcvd-stage-progress-fill:" in cockpit_markup
    stage_button_calls = [(label, kwargs) for label, kwargs in fake_st.button_calls if kwargs.get("key", "").startswith("cockpit-stage-card-")]
    assert len(stage_button_calls) == 2
    assert any("**SER vs Nm**" in label for label, _ in stage_button_calls)
    assert all(kwargs.get("type") == "secondary" for _, kwargs in stage_button_calls)
    assert "#### Selected stage: 01 SER vs Nm" in cockpit_markup
    assert "#### Active tasks for 01" in cockpit_markup
    assert "#### Task breakdown for 01" in cockpit_markup
    assert ("Active tasks for 01", {"expanded": True}) in fake_st.expander_calls
    assert ("Task breakdown for 01", {"expanded": True}) in fake_st.expander_calls
    assert "Workers" in [label for label, _ in fake_st.expander_calls]
    assert "mcvd-task-state" in cockpit_markup
    assert "SER vs Nm" in cockpit_markup
    assert "LoD vs distance" not in cockpit_markup


def test_launch_resume_review_limits_actions_to_resume_or_cancel(monkeypatch) -> None:
    app = _load_app_module()

    class FakeStreamlit:
        def __init__(self) -> None:
            self.session_state = {
                "launch_resume_confirm": {
                    "spec": app.LaunchSpec(stage_ids=(1,), modes=("Hybrid",), ablation="on", resume=True),
                    "preview_paths": [],
                    "context": {},
                }
            }
            self.button_labels: list[str] = []
            self.warning_messages: list[str] = []
            self.caption_messages: list[str] = []

        def info(self, *args, **kwargs) -> None:
            return None

        def warning(self, message: str, *args, **kwargs) -> None:
            self.warning_messages.append(str(message))

        def caption(self, message: str, *args, **kwargs) -> None:
            self.caption_messages.append(str(message))

        def code(self, *args, **kwargs) -> None:
            return None

        def columns(self, spec, *args, **kwargs):
            count = spec if isinstance(spec, int) else len(spec)
            return [_FakeBlock() for _ in range(count)]

        def button(self, label: str, *args, **kwargs) -> bool:
            self.button_labels.append(str(label))
            return False

    fake_st = FakeStreamlit()
    monkeypatch.setattr(app, "st", fake_st)
    monkeypatch.setattr(app, "_render_dialog_table", lambda *args, **kwargs: None)
    monkeypatch.setattr(app, "plan_stage_reset_scope", lambda *args, **kwargs: {"all_targets": []})

    app._render_launch_resume_confirmation_dialog()

    assert fake_st.button_labels == ["Resume", "Cancel"]
    combined_copy = " ".join([*fake_st.warning_messages, *fake_st.caption_messages]).lower()
    assert "resume is enabled" in combined_copy
    assert "run without resume" not in combined_copy
    assert "clean and run" not in combined_copy
    assert "fresh" not in combined_copy


def test_launch_resume_conflict_uses_clear_button_labels(monkeypatch) -> None:
    app = _load_app_module()

    class FakeStreamlit:
        def __init__(self) -> None:
            self.session_state = {
                "launch_resume_confirm": {
                    "spec": app.LaunchSpec(stage_ids=(1,), modes=("Hybrid",), ablation="on", resume=False),
                    "preview_paths": [],
                    "context": {},
                }
            }
            self.button_labels: list[str] = []
            self.warning_messages: list[str] = []
            self.caption_messages: list[str] = []

        def info(self, *args, **kwargs) -> None:
            return None

        def warning(self, message: str, *args, **kwargs) -> None:
            self.warning_messages.append(str(message))

        def caption(self, message: str, *args, **kwargs) -> None:
            self.caption_messages.append(str(message))

        def code(self, *args, **kwargs) -> None:
            return None

        def columns(self, spec, *args, **kwargs):
            count = spec if isinstance(spec, int) else len(spec)
            return [_FakeBlock() for _ in range(count)]

        def button(self, label: str, *args, **kwargs) -> bool:
            self.button_labels.append(str(label))
            return False

    fake_st = FakeStreamlit()
    monkeypatch.setattr(app, "st", fake_st)
    monkeypatch.setattr(app, "_render_dialog_table", lambda *args, **kwargs: None)
    monkeypatch.setattr(app, "plan_stage_reset_scope", lambda *args, **kwargs: {"all_targets": []})

    app._render_launch_resume_confirmation_dialog()

    assert fake_st.button_labels == ["Resume", "Run without resume", "Clean and run", "Cancel"]
    combined_copy = " ".join([*fake_st.warning_messages, *fake_st.caption_messages]).lower()
    assert "existing run data" in combined_copy
    assert "fresh" not in combined_copy


def test_launch_resume_dialog_title_route_tracks_resume_flag() -> None:
    app = _load_app_module()

    assert app._launch_resume_confirmation_prefers_resume_title(
        {"spec": app.LaunchSpec(stage_ids=(1,), modes=("Hybrid",), ablation="on", resume=True)}
    )
    assert not app._launch_resume_confirmation_prefers_resume_title(
        {"spec": app.LaunchSpec(stage_ids=(1,), modes=("Hybrid",), ablation="on", resume=False)}
    )
    assert not app._launch_resume_confirmation_prefers_resume_title({})


def test_confirmation_dialogs_use_large_width() -> None:
    app = _load_app_module()
    module = ast.parse(Path(app.__file__).read_text(encoding="utf-8"))
    dialog_decorators: list[ast.Call] = []
    for node in ast.walk(module):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        for decorator in node.decorator_list:
            if (
                isinstance(decorator, ast.Call)
                and isinstance(decorator.func, ast.Attribute)
                and decorator.func.attr == "dialog"
                and isinstance(decorator.func.value, ast.Name)
                and decorator.func.value.id == "st"
            ):
                dialog_decorators.append(decorator)

    assert dialog_decorators
    for decorator in dialog_decorators:
        width_keywords = [keyword.value for keyword in decorator.keywords if keyword.arg == "width"]
        assert len(width_keywords) == 1
        assert isinstance(width_keywords[0], ast.Constant)
        assert width_keywords[0].value == "large"


def test_launch_resume_confirmation_clears_when_launch_spec_changes(monkeypatch) -> None:
    app = _load_app_module()

    class FakeStreamlit:
        def __init__(self) -> None:
            self.session_state: dict[str, object] = {}

    fake_st = FakeStreamlit()
    pending_spec = app.LaunchSpec(stage_ids=(1,), modes=("Hybrid",), ablation="on", resume=True)
    changed_spec = app.LaunchSpec(stage_ids=(1,), modes=("Hybrid",), ablation="on", resume=False)
    fake_st.session_state["launch_resume_confirm"] = {"spec": pending_spec}

    monkeypatch.setattr(app, "st", fake_st)

    app._clear_stale_launch_resume_confirmation(pending_spec)
    assert fake_st.session_state["launch_resume_confirm"] == {"spec": pending_spec}

    app._clear_stale_launch_resume_confirmation(changed_spec)
    assert fake_st.session_state["launch_resume_confirm"] is None


def test_render_cockpit_places_workers_in_responsive_grid(monkeypatch) -> None:
    app = _load_app_module()
    fake_st = _FakeTelemetryStreamlit({"pid": 123, "launch_id": "run-123"})
    active_run = {"pid": 123, "launch_id": "run-123", "stage_ids": (1,)}
    progress = SimpleNamespace(
        status_mode="MoSK",
        status_sweep="SER vs Nm",
        event_count=4,
        last_timestamp=100.0,
        session_meta={"max_workers": 2, "parallel_modes": 1},
        workers={
            '["worker","MoSK","ctrl_off",0]': ("MoSK | CTRL off | Worker 00", "SER vs Nm | idle"),
            '["worker","MoSK","ctrl_off",1]': ("MoSK | CTRL off | Worker 01", "SER vs Nm | running"),
        },
    )
    stage = SimpleNamespace(stage_id=1, title="Simulate")

    monkeypatch.setattr(app, "st", fake_st)
    monkeypatch.setattr(app, "stage_statuses", lambda progress, stage_ids, running: [stage])
    monkeypatch.setattr(app, "current_stage", lambda stage_models: stage)
    monkeypatch.setattr(app, "flowchart_html", lambda selected_stage: "<div>flow</div>")
    monkeypatch.setattr(app, "active_tasks", lambda progress, limit=10: [])
    monkeypatch.setattr(app.time, "time", lambda: 103.0)

    app._render_cockpit(active_run, progress=progress, running=True)

    cockpit_markup = "".join(fake_st.markdown_calls)
    assert ("Workers", {"expanded": True}) in fake_st.expander_calls
    assert "#### Workers" in cockpit_markup
    assert 'class="mcvd-worker-summary"' in cockpit_markup
    assert 'class="mcvd-worker-grid"' in cockpit_markup
    assert cockpit_markup.count('class="mcvd-worker-card"') == 2
    assert "Worker slot 00" in cockpit_markup
    assert "MoSK | CTRL off" in cockpit_markup
    assert "SER vs Nm" in cockpit_markup


def test_worker_grid_groups_parallel_mode_assignments_by_slot() -> None:
    app = _load_app_module()
    progress = SimpleNamespace(
        session_meta={
            "max_workers": 2,
            "parallel_modes": 3,
            "share_ablation_workers": True,
        },
        workers={
            '["worker","MoSK","ctrl_off",0]': (
                "MoSK | CTRL off | Worker 00",
                "MoSK | CTRL off | SER/SNR vs distance (MoSK) | d=85 um | seed 1",
            ),
            '["worker","CSK","ctrl_off",0]': (
                "CSK | CTRL off | Worker 00",
                "CSK | CTRL off | SER/SNR vs distance (CSK) | d=85 um | seed 2",
            ),
            '["worker","Hybrid","ctrl_off",1]': (
                "Hybrid | CTRL off | Worker 01",
                "Stage 02 LoD | Hybrid | CTRL off | d=86 um",
            ),
        },
    )

    markup = app._worker_grid_html(progress)

    assert markup.count('class="mcvd-worker-card"') == 2
    assert "Worker slot 00" in markup
    assert "Worker slot 01" in markup
    assert "2 active | 2 scopes" in markup
    assert "MoSK | CTRL off" in markup
    assert "CSK | CTRL off" in markup
    assert "Hybrid | CTRL off" in markup
    assert "Shared total pool" in markup


def test_render_live_telemetry_fast_section_handles_malformed_run(monkeypatch) -> None:
    app = _load_app_module()
    fake_st = _FakeTelemetryStreamlit({"pid": 123})
    malformed_run = {"pid": 123, "started_at": 1.0}
    tracked: list[tuple[dict[str, Any], bool]] = []

    monkeypatch.setattr(app, "st", fake_st)
    monkeypatch.setattr(app, "_active_run_is_live", lambda run: True)
    monkeypatch.setattr(app, "_track_active_run_transition", lambda run, running: tracked.append((run, running)))
    monkeypatch.setattr(app, "_render_live_elapsed_timer", lambda *args, **kwargs: None)

    app._render_live_telemetry_fast_section(malformed_run)

    assert tracked == [(malformed_run, True)]


def test_render_sidebar_run_state_tracks_stopped_runs(monkeypatch) -> None:
    app = _load_app_module()
    active_run = {
        "pid": 123,
        "launch_id": "run-123",
        "runner": "pipeline",
        "command_display": "cmd",
        "started_at": 1.0,
        "log_path": "results/logs/dashboard/example.log",
    }
    fake_st = _FakeSidebarStreamlit(active_run)
    tracked: list[tuple[dict[str, Any], bool]] = []

    monkeypatch.setattr(app, "st", fake_st)
    monkeypatch.setattr(app, "_panel_section", lambda *args, **kwargs: _FakeBlock())
    monkeypatch.setattr(app, "active_run_is_running", lambda active_run: False)
    monkeypatch.setattr(app, "_track_active_run_transition", lambda run, running: tracked.append((run, running)))

    app._render_sidebar_run_state(active_run)

    assert tracked == [(active_run, False)]
    assert fake_st.fragment_cadences == [None]


def test_render_sidebar_run_state_handles_malformed_live_run(monkeypatch) -> None:
    app = _load_app_module()
    active_run = {"pid": 123, "started_at": 1.0}
    fake_st = _FakeSidebarStreamlit(active_run)
    tracked: list[tuple[dict[str, Any], bool]] = []

    monkeypatch.setattr(app, "st", fake_st)
    monkeypatch.setattr(app, "_panel_section", lambda *args, **kwargs: _FakeBlock())
    monkeypatch.setattr(app, "active_run_is_running", lambda active_run: True)
    monkeypatch.setattr(app, "_track_active_run_transition", lambda run, running: tracked.append((run, running)))
    monkeypatch.setattr(app, "_render_live_elapsed_timer", lambda *args, **kwargs: None)

    app._render_sidebar_run_state(active_run)

    assert tracked == [(active_run, True)]
    assert fake_st.fragment_cadences == [app.SIDEBAR_MONITOR_INTERVAL]


def test_recent_results_ttl_matches_slow_telemetry_cadence() -> None:
    app = _load_app_module()

    assert app.SLOW_TELEMETRY_INTERVAL.endswith("s")
    assert app.RECENT_RESULTS_TTL_SECONDS == int(app.SLOW_TELEMETRY_INTERVAL[:-1])


def test_workspace_maintenance_blocks_live_global_dashboard_run(monkeypatch) -> None:
    app = _load_app_module()

    class FakeStreamlit:
        session_state: dict[str, Any] = {"active_run": None}

    monkeypatch.setattr(app, "st", FakeStreamlit())
    monkeypatch.setattr(app, "_active_run_is_live", lambda run: bool(run and run.get("pid") == 123))
    monkeypatch.setattr(app, "_global_active_run", lambda: {"pid": 123})

    assert app._workspace_maintenance_block_reason() == "A dashboard-launched run is still active in another session."


def test_user_presets_write_uses_atomic_replace_under_guard(monkeypatch, tmp_path) -> None:
    app = _load_app_module()
    preset_path = tmp_path / "state" / "user_presets.json"
    guard_entries: list[str] = []

    @contextmanager
    def fake_guard():
        guard_entries.append("enter")
        yield

    monkeypatch.setattr(app, "USER_PRESETS_PATH", preset_path)
    monkeypatch.setattr(app, "_active_run_manifest_guard", fake_guard)

    app._write_user_presets(
        [
            {
                "key": "abc",
                "name": "Demo",
                "description": "",
                "created_at": 1.0,
                "updated_at": 1.0,
                "ui_state": {"selected_dashboard_page": "Run setup"},
            }
        ]
    )

    assert guard_entries == ["enter"]
    assert app._load_user_presets()[0]["name"] == "Demo"
    assert list(preset_path.parent.glob("*.tmp")) == []


def test_user_presets_honor_dashboard_state_dir_env(monkeypatch, tmp_path) -> None:
    app = _load_app_module()
    default_preset_path = tmp_path / "real-dashboard-state" / "user_presets.json"
    state_dir = _isolate_dashboard_state(monkeypatch, tmp_path)

    @contextmanager
    def fake_guard():
        yield

    monkeypatch.setattr(app, "USER_PRESETS_PATH", default_preset_path)
    monkeypatch.setattr(app, "_active_run_manifest_guard", fake_guard)

    app._write_user_presets(
        [
            {
                "key": "abc",
                "name": "Demo",
                "description": "",
                "created_at": 1.0,
                "updated_at": 1.0,
                "ui_state": {"selected_dashboard_page": "Run setup"},
            }
        ]
    )

    assert (state_dir / "user_presets.json").exists()
    assert not default_preset_path.exists()
    assert app._load_user_presets()[0]["name"] == "Demo"


def test_user_presets_repair_malformed_timestamps(monkeypatch, tmp_path) -> None:
    app = _load_app_module()
    preset_path = tmp_path / "state" / "user_presets.json"

    @contextmanager
    def fake_guard():
        yield

    monkeypatch.setattr(app, "USER_PRESETS_PATH", preset_path)
    monkeypatch.setattr(app, "_active_run_manifest_guard", fake_guard)
    monkeypatch.setattr(app.time, "time", lambda: 1234.5)
    preset_path.parent.mkdir(parents=True)
    preset_path.write_text(
        json.dumps(
            {
                "presets": [
                    {
                        "key": "bad-timestamps",
                        "name": "Malformed timestamps",
                        "description": "",
                        "created_at": "not-a-timestamp",
                        "updated_at": {"bad": True},
                        "ui_state": {"selected_dashboard_page": "Run setup"},
                    }
                ]
            }
        ),
        encoding="utf-8",
    )

    presets = app._load_user_presets()

    assert len(presets) == 1
    assert presets[0]["created_at"] == 1234.5
    assert presets[0]["updated_at"] == 1234.5


def test_user_presets_repair_out_of_range_timestamps(monkeypatch, tmp_path) -> None:
    app = _load_app_module()
    preset_path = tmp_path / "state" / "user_presets.json"

    @contextmanager
    def fake_guard():
        yield

    monkeypatch.setattr(app, "USER_PRESETS_PATH", preset_path)
    monkeypatch.setattr(app, "_active_run_manifest_guard", fake_guard)
    monkeypatch.setattr(app.time, "time", lambda: 1234.5)
    preset_path.parent.mkdir(parents=True)
    preset_path.write_text(
        json.dumps(
            {
                "presets": [
                    {
                        "key": "extreme-timestamps",
                        "name": "Extreme timestamps",
                        "description": "",
                        "created_at": 1e100,
                        "updated_at": -1.0,
                        "ui_state": {"selected_dashboard_page": "Run setup"},
                    }
                ]
            }
        ),
        encoding="utf-8",
    )

    presets = app._load_user_presets()

    assert len(presets) == 1
    assert presets[0]["created_at"] == 1234.5
    assert presets[0]["updated_at"] == 1234.5
    app.time.localtime(presets[0]["updated_at"])


def test_collect_persistable_state_clears_total_budget_when_ablation_workers_shared(monkeypatch) -> None:
    app = _load_app_module()
    fake_st = SimpleNamespace(
        session_state={
            "launch_share_ablation_workers": True,
            "launch_ablation_total_worker_budget": True,
        }
    )
    monkeypatch.setattr(app, "st", fake_st)

    payload = app._collect_persistable_ui_state()

    assert fake_st.session_state["launch_ablation_total_worker_budget"] is False
    assert payload["launch_ablation_total_worker_budget"] is False


def test_user_preset_update_requires_confirmation_before_write(monkeypatch) -> None:
    app = _load_app_module()
    preset = {
        "key": "abc",
        "name": "Demo",
        "description": "",
        "created_at": 1.0,
        "updated_at": 1.0,
        "ui_state": {"launch_num_seeds": 1},
    }
    fake_st = _FakePresetStreamlit(clicked={"Update from current"})
    writes: list[list[dict[str, Any]]] = []

    monkeypatch.setattr(app, "st", fake_st)
    monkeypatch.setattr(app, "_load_user_presets", lambda: [dict(preset)])
    monkeypatch.setattr(app, "_write_user_presets", lambda presets: writes.append([dict(item) for item in presets]))

    try:
        app._render_user_preset_bar("workbench", current_ui_state={"launch_num_seeds": 8})
    except RuntimeError as exc:
        assert str(exc) == "rerun"

    assert writes == []
    assert fake_st.session_state["workbench_user_preset_pending_action"]["action"] == "update"


def test_user_preset_update_confirmation_writes_selected_preset(monkeypatch) -> None:
    app = _load_app_module()
    preset = {
        "key": "abc",
        "name": "Demo",
        "description": "",
        "created_at": 1.0,
        "updated_at": 1.0,
        "ui_state": {"launch_num_seeds": 1},
    }
    session_state = {
        "workbench_user_preset_pending_action": {
            "action": "update",
            "key": "abc",
            "name": "Demo",
            "ui_state": {"launch_num_seeds": 8},
        }
    }
    fake_st = _FakePresetStreamlit(clicked={"Confirm update"}, session_state=session_state)
    writes: list[list[dict[str, Any]]] = []

    monkeypatch.setattr(app, "st", fake_st)
    monkeypatch.setattr(app, "_load_user_presets", lambda: [dict(preset)])
    monkeypatch.setattr(app, "_write_user_presets", lambda presets: writes.append([dict(item) for item in presets]))

    try:
        app._render_user_preset_bar("workbench", current_ui_state={"launch_num_seeds": 8})
    except RuntimeError as exc:
        assert str(exc) == "rerun"

    assert writes[-1][0]["ui_state"] == {"launch_num_seeds": 8}
    assert fake_st.session_state["workbench_user_preset_pending_action"] is None


def test_user_preset_delete_requires_confirmation_before_write(monkeypatch) -> None:
    app = _load_app_module()
    preset = {
        "key": "abc",
        "name": "Demo",
        "description": "",
        "created_at": 1.0,
        "updated_at": 1.0,
        "ui_state": {"launch_num_seeds": 1},
    }
    fake_st = _FakePresetStreamlit(clicked={"Delete preset"})
    writes: list[list[dict[str, Any]]] = []

    monkeypatch.setattr(app, "st", fake_st)
    monkeypatch.setattr(app, "_load_user_presets", lambda: [dict(preset)])
    monkeypatch.setattr(app, "_write_user_presets", lambda presets: writes.append([dict(item) for item in presets]))

    try:
        app._render_user_preset_bar("workbench", current_ui_state={"launch_num_seeds": 8})
    except RuntimeError as exc:
        assert str(exc) == "rerun"

    assert writes == []
    assert fake_st.session_state["workbench_user_preset_pending_action"]["action"] == "delete"


def test_user_preset_delete_confirmation_removes_selected_preset(monkeypatch) -> None:
    app = _load_app_module()
    presets = [
        {
            "key": "abc",
            "name": "Demo",
            "description": "",
            "created_at": 1.0,
            "updated_at": 1.0,
            "ui_state": {"launch_num_seeds": 1},
        },
        {
            "key": "keep",
            "name": "Keep",
            "description": "",
            "created_at": 1.0,
            "updated_at": 1.0,
            "ui_state": {"launch_num_seeds": 2},
        },
    ]
    session_state = {
        "workbench_user_preset_pending_action": {
            "action": "delete",
            "key": "abc",
            "name": "Demo",
        }
    }
    fake_st = _FakePresetStreamlit(clicked={"Confirm delete"}, session_state=session_state)
    writes: list[list[dict[str, Any]]] = []

    monkeypatch.setattr(app, "st", fake_st)
    monkeypatch.setattr(app, "_load_user_presets", lambda: [dict(item) for item in presets])
    monkeypatch.setattr(app, "_write_user_presets", lambda presets: writes.append([dict(item) for item in presets]))

    try:
        app._render_user_preset_bar("workbench", current_ui_state={"launch_num_seeds": 8})
    except RuntimeError as exc:
        assert str(exc) == "rerun"

    assert [item["key"] for item in writes[-1]] == ["keep"]
    assert fake_st.session_state["workbench_user_preset_pending_action"] is None


def test_build_launch_spec_clamps_stale_disabled_parallel_state(monkeypatch, tmp_path) -> None:
    from streamlit.testing.v1 import AppTest

    app = _load_app_module()
    state_dir = _isolate_dashboard_state(monkeypatch, tmp_path)
    at = AppTest.from_file(str(Path(app.__file__)), default_timeout=60)
    at.run()
    at.segmented_control[0].set_value("Run setup")
    at.run()
    at.session_state["launch_ts_parallel"] = 999
    at.session_state["launch_point_workers"] = 999
    at.run()

    assert len(at.exception) == 0
    assert (state_dir / "active_run.json").exists()


def test_queued_user_preset_preserves_navigation_after_widgets_exist(monkeypatch, tmp_path) -> None:
    from streamlit.testing.v1 import AppTest

    app = _load_app_module()
    state_dir = _isolate_dashboard_state(monkeypatch, tmp_path)
    at = AppTest.from_file(str(Path(app.__file__)), default_timeout=60)
    at.run()
    at.segmented_control[0].set_value("Results")
    at.run()
    at.radio[0].set_value("Logs")
    at.run()
    at.segmented_control[0].set_value("Run setup")
    at.run()
    at.session_state["selected_results_page"] = "Logs"

    at.session_state["_pending_ui_preset_state"] = {
        "selected_dashboard_page": "Overview",
        "selected_results_page": "Debug",
        "selected_stages": [1, 2],
        "selected_modes": ["Hybrid"],
        "launch_num_seeds": 9,
        "launch_sequence_length": 700,
    }
    at.run()

    assert len(at.exception) == 0
    assert at.session_state["selected_dashboard_page"] == "Run setup"
    assert at.session_state["selected_results_page"] == "Logs"
    assert at.session_state["selected_stages"] == [1, 2]
    assert at.session_state["selected_modes"] == ["Hybrid"]
    assert at.session_state["launch_num_seeds"] == 9
    assert at.session_state["launch_sequence_length"] == 700
    assert (state_dir / "active_run.json").exists()


def test_run_setup_form_state_survives_section_switch(monkeypatch, tmp_path) -> None:
    from streamlit.testing.v1 import AppTest

    app = _load_app_module()
    _isolate_dashboard_state(monkeypatch, tmp_path)
    at = AppTest.from_file(str(Path(app.__file__)), default_timeout=60)
    at.run()
    at.segmented_control[0].set_value("Run setup")
    at.run()
    at.session_state["selected_stages"] = [1, 2]
    at.session_state["selected_modes"] = ["Hybrid"]
    at.session_state["launch_num_seeds"] = 9
    at.session_state["launch_sequence_length"] = 700
    at.run()

    at.segmented_control[0].set_value("Results")
    at.run()
    at.segmented_control[0].set_value("Run setup")
    at.run()

    assert len(at.exception) == 0
    assert at.session_state["selected_dashboard_page"] == "Run setup"
    assert at.session_state["selected_stages"] == [1, 2]
    assert at.session_state["selected_modes"] == ["Hybrid"]
    assert at.session_state["launch_num_seeds"] == 9
    assert at.session_state["launch_sequence_length"] == 700


def test_shared_ctrl_workers_keep_total_budget_control_visible(monkeypatch, tmp_path) -> None:
    from streamlit.testing.v1 import AppTest

    def widget_by_key(widgets, key):
        for widget in widgets:
            if widget.key == key:
                return widget
        raise AssertionError(f"Widget with key {key!r} was not rendered")

    app = _load_app_module()
    _isolate_dashboard_state(monkeypatch, tmp_path)
    at = AppTest.from_file(str(Path(app.__file__)), default_timeout=120)
    at.run()
    at.segmented_control[0].set_value("Run setup")
    at.run()
    widget_by_key(at.checkbox, "launch_ablation_parallel").set_value(True)
    at.run()
    widget_by_key(at.checkbox, "launch_share_ablation_workers").set_value(True)
    at.run()

    ctrl_worker_controls = [
        widget
        for widget in at.checkbox
        if widget.label in {
            "Run CTRL branches concurrently",
            "Share workers across CTRL branches",
            "Treat max workers as total across CTRL branches",
        }
    ]
    total_budget_controls = [
        widget
        for widget in at.checkbox
        if widget.label == "Treat max workers as total across CTRL branches"
    ]

    assert len(at.exception) == 0
    assert len(ctrl_worker_controls) == 3
    assert len(total_budget_controls) == 1
    assert total_budget_controls[0].value is True
    assert total_budget_controls[0].disabled is True
    assert total_budget_controls[0].key == "launch_ablation_total_worker_budget_shared"
    assert at.session_state["launch_ablation_total_worker_budget"] is False


def test_isi_parallel_clears_when_branch_mode_disables_it(monkeypatch, tmp_path) -> None:
    from streamlit.testing.v1 import AppTest

    def widget_by_key(widgets, key):
        for widget in widgets:
            if widget.key == key:
                return widget
        raise AssertionError(f"Widget with key {key!r} was not rendered")

    app = _load_app_module()
    _isolate_dashboard_state(monkeypatch, tmp_path)
    at = AppTest.from_file(str(Path(app.__file__)), default_timeout=60)
    at.run()
    at.segmented_control[0].set_value("Run setup")
    at.run()
    widget_by_key(at.checkbox, "launch_enable_isi").set_value(True)
    at.run()
    widget_by_key(at.selectbox, "launch_isi_ablation").set_value("both")
    at.run()
    widget_by_key(at.checkbox, "launch_isi_parallel").set_value(True)
    at.run()
    assert at.session_state["launch_isi_parallel"] is True

    widget_by_key(at.selectbox, "launch_isi_ablation").set_value("on")
    at.run()

    isi_parallel_controls = [
        widget for widget in at.checkbox if widget.label == "Parallelize ISI branches"
    ]
    assert len(at.exception) == 0
    assert len(isi_parallel_controls) == 1
    assert isi_parallel_controls[0].key == "launch_isi_parallel_disabled"
    assert isi_parallel_controls[0].value is False
    assert isi_parallel_controls[0].disabled is True
    assert at.session_state["launch_isi_parallel"] is False


def test_builtin_preset_preview_rows_expose_pipeline_defaults() -> None:
    app = _load_app_module()

    verify_rows = {row["Parameter"]: row["Preset value"] for row in app._builtin_preset_preview_rows("verify")}
    ieee_rows = {row["Parameter"]: row["Preset value"] for row in app._builtin_preset_preview_rows("ieee")}
    production_rows = {row["Parameter"]: row["Preset value"] for row in app._builtin_preset_preview_rows("production")}

    assert app.BUILT_IN_PRESET_OPTIONS == ("verify", "ieee", "production")
    assert verify_rows["Seeds per point"] == "4"
    assert verify_rows["Sequence length"] == "200 symbols"
    assert ieee_rows["Target CI"] == "0.004"
    assert "250 symbols" in ieee_rows["LoD search"]
    assert production_rows["LoD validation"] == "1000 symbols"
    assert production_rows["Ts safety"] == "allow exceed; warn only"


def test_builtin_preset_preview_renders_in_run_setup_and_config_preview(monkeypatch, tmp_path) -> None:
    from streamlit.testing.v1 import AppTest

    def widget_by_key(widgets, key):
        for widget in widgets:
            if widget.key == key:
                return widget
        raise AssertionError(f"Widget with key {key!r} was not rendered")

    app = _load_app_module()
    _isolate_dashboard_state(monkeypatch, tmp_path)
    at = AppTest.from_file(str(Path(app.__file__)), default_timeout=60)
    at.run()
    at.segmented_control[0].set_value("Run setup")
    at.run()
    widget_by_key(at.checkbox, "launch_preset_enabled").set_value(True)
    at.run()
    widget_by_key(at.selectbox, "launch_preset").set_value("production")
    at.run()

    markdown_values = [str(markdown.value) for markdown in at.markdown]
    assert len(at.exception) == 0
    assert at.session_state["launch_preset_enabled"] is True
    assert at.session_state["launch_preset"] == "production"
    assert "##### Preset preview" in markdown_values
    assert "### Config preview" in markdown_values
    assert "#### Preset effect on launch" in markdown_values
    assert "#### Built-in preset parameters" in markdown_values


def test_dashboard_selects_offscreen_matplotlib_backend_before_importing_pyplot() -> None:
    # The dashboard module imports pyplot before streamlit sets MPLBACKEND, so the
    # module itself must choose the off-screen backend when nothing else did.
    tree = ast.parse(Path(_load_app_module().__file__).read_text(encoding="utf-8"))
    backend_guard_line = None
    pyplot_import_line = None
    for node in tree.body:
        if isinstance(node, ast.If) and backend_guard_line is None:
            for call in ast.walk(node):
                if (
                    isinstance(call, ast.Call)
                    and isinstance(call.func, ast.Attribute)
                    and call.func.attr == "use"
                    and isinstance(call.func.value, ast.Name)
                    and call.func.value.id == "matplotlib"
                    and [arg.value for arg in call.args if isinstance(arg, ast.Constant)] == ["Agg"]
                ):
                    backend_guard_line = node.lineno
                    assert "MPLBACKEND" in ast.unparse(node.test)
        if isinstance(node, ast.Import) and any(alias.name == "matplotlib.pyplot" for alias in node.names):
            pyplot_import_line = node.lineno

    assert backend_guard_line is not None
    assert pyplot_import_line is not None
    assert backend_guard_line < pyplot_import_line


def _app_test_with_tmp_results(monkeypatch, tmp_path: Path):
    from streamlit.testing.v1 import AppTest

    app = _load_app_module()
    _isolate_dashboard_state(monkeypatch, tmp_path)
    project_root = workspace.PROJECT_ROOT
    _patch_workspace_roots(monkeypatch, tmp_path / "repo")
    monkeypatch.setattr(workspace, "PROJECT_ROOT", project_root)
    (workspace.DATA_DIR / "example.csv").write_text("x,y\n1,2\n3,4\n", encoding="utf-8")
    (workspace.LOGS_DIR / "example.log").write_text("line\n", encoding="utf-8")
    return AppTest.from_file(str(Path(app.__file__)), default_timeout=120)


def _run_without_app_exception(at, step: str) -> None:
    at.run()
    messages = [str(exc.message) for exc in at.exception]
    assert not messages, f"{step}: {messages}"


def test_every_dashboard_page_and_results_section_renders_without_session_state_errors(
    monkeypatch, tmp_path
) -> None:
    at = _app_test_with_tmp_results(monkeypatch, tmp_path)
    _run_without_app_exception(at, "first run")
    assert tuple(at.segmented_control[0].options) == TOP_LEVEL_PAGES

    for page in (*TOP_LEVEL_PAGES, "Overview"):
        at.segmented_control[0].set_value(page)
        _run_without_app_exception(at, f"page {page}")
        assert at.session_state["selected_dashboard_page"] == page
        assert at.session_state["_nav_selected_dashboard_page"] == page

    at.segmented_control[0].set_value("Results")
    _run_without_app_exception(at, "page Results")
    assert tuple(at.radio[0].options) == RESULTS_PAGES
    for section in (*RESULTS_PAGES, "Workspace Manager"):
        at.radio[0].set_value(section)
        _run_without_app_exception(at, f"results section {section}")
        assert at.session_state["selected_results_page"] == section
        assert at.session_state["_nav_selected_results_page"] == section
    import matplotlib

    assert matplotlib.get_backend().lower() == "agg"

    at.segmented_control[0].set_value(None)
    _run_without_app_exception(at, "page selector cleared")
    assert at.session_state["_nav_selected_dashboard_page"] in TOP_LEVEL_PAGES
    _run_without_app_exception(at, "rerun after page selector cleared")
    assert at.session_state["selected_dashboard_page"] in TOP_LEVEL_PAGES


def test_run_setup_controls_presets_and_reset_run_without_session_state_errors(monkeypatch, tmp_path) -> None:
    def widget_by_key(widgets, key):
        for widget in widgets:
            if widget.key == key:
                return widget
        raise AssertionError(f"Widget with key {key!r} was not rendered")

    at = _app_test_with_tmp_results(monkeypatch, tmp_path)
    _run_without_app_exception(at, "first run")
    at.segmented_control[0].set_value("Run setup")
    _run_without_app_exception(at, "page Run setup")

    checkbox_keys = [widget.key for widget in at.checkbox if widget.key and not widget.disabled]
    assert "launch_enable_isi" in checkbox_keys
    for key in checkbox_keys:
        if key == "auto_refresh":
            continue
        widgets = [widget for widget in at.checkbox if widget.key == key and not widget.disabled]
        if not widgets:
            continue
        widgets[0].set_value(not widgets[0].value)
        _run_without_app_exception(at, f"checkbox {key}")

    # launch_config_mode is left alone: its edited-YAML option writes the run-only
    # config under the project tree, which an AppTest script cannot redirect.
    # Streamlit 1.57 exposes formatted labels in Radio.options but expects
    # the underlying option values in set_value. Exercise the actual mode keys.
    app = _load_app_module()
    performance_keys = [item.key for item in app.performance_mode_options(app.detect_cpu_profile())]
    for key, options in (
        ("performance_mode_ui", performance_keys),
        ("launch_ablation", list(widget_by_key(at.radio, "launch_ablation").options)),
    ):
        for option in options:
            radio = widget_by_key(at.radio, key)
            if radio.disabled:
                break
            radio.set_value(option)
            _run_without_app_exception(at, f"radio {key} = {option}")
            assert at.session_state[key] == option
        assert at.session_state["selected_dashboard_page"] == "Run setup"

    modes = list(widget_by_key(at.multiselect, "selected_modes").options)
    for selection in (modes[:1], modes[:2], modes):
        widget_by_key(at.multiselect, "selected_modes").set_value(selection)
        _run_without_app_exception(at, f"modes {selection}")

    for key in ("workbench_recipe_core", "workbench_recipe_sensitivity", "workbench_recipe_timing", "workbench_recipe_capacity"):
        widget_by_key(at.button, key).click()
        _run_without_app_exception(at, f"button {key}")

    widget_by_key(at.text_input, "workbench_user_preset_name").input("smoke preset")
    _run_without_app_exception(at, "preset name")
    widget_by_key(at.button, "workbench_user_preset_save").click()
    _run_without_app_exception(at, "save user preset")
    widget_by_key(at.button, "workbench_user_preset_apply").click()
    _run_without_app_exception(at, "apply user preset")
    _run_without_app_exception(at, "rerun after applying user preset")
    assert at.session_state["selected_dashboard_page"] == "Run setup"

    widget_by_key(at.button, "workbench_reset_defaults").click()
    _run_without_app_exception(at, "reset run form")
    assert at.session_state["selected_dashboard_page"] == "Run setup"

    at.segmented_control[0].set_value("Results")
    _run_without_app_exception(at, "page Results after reset")
    at.segmented_control[0].set_value("Run setup")
    _run_without_app_exception(at, "page Run setup after reset")


def test_provenance_bundle_includes_csv_sidecar_and_manifest(tmp_path, monkeypatch) -> None:
    app = _load_app_module()
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    _patch_workspace_roots(monkeypatch, repo_root)
    csv_path = workspace.DATA_DIR / "ser_vs_nm_hybrid.csv"
    csv_path.write_text("Nm,ser\n100,0.1\n", encoding="utf-8")
    csv_path.with_suffix(".csv.meta.json").write_text('{"config_sha256": "abc"}', encoding="utf-8")

    payload, error = app._read_provenance_bundle_bytes(csv_path)

    assert error is None
    assert payload is not None
    with zipfile.ZipFile(BytesIO(payload), "r") as archive:
        names = set(archive.namelist())
        assert "results/data/ser_vs_nm_hybrid.csv" in names
        assert "results/data/ser_vs_nm_hybrid.csv.meta.json" in names
        manifest = json.loads(archive.read("manifest.json").decode("utf-8"))
    assert manifest["bundle_type"] == "mc_bridge_csv_provenance"
    assert manifest["metadata_sidecar_present"] is True
    assert {item["path"] for item in manifest["files"]} >= {
        "results/data/ser_vs_nm_hybrid.csv",
        "results/data/ser_vs_nm_hybrid.csv.meta.json",
    }
