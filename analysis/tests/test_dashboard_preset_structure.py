"""Tests for dashboard preset structure and configuration round trips."""

from __future__ import annotations

import ast
from pathlib import Path


APP_PATH = Path("analysis/dashboard/app.py")


def _module() -> ast.Module:
    return ast.parse(APP_PATH.read_text(encoding="utf-8"))


def _function_node(name: str) -> ast.FunctionDef:
    module = _module()
    for node in module.body:
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return node
    raise AssertionError(f"Function {name!r} not found in {APP_PATH}")


def test_main_consumes_pending_preset_before_navigation_widgets() -> None:
    source = APP_PATH.read_text(encoding="utf-8")
    func = _function_node("main")
    lines = source.splitlines()
    body = "\n".join(lines[func.lineno - 1 : func.end_lineno])

    assert "_consume_pending_ui_preset_state()" in body
    assert body.index("_consume_pending_ui_preset_state()") < body.index("_render_sidebar(")
    assert body.index("_consume_pending_ui_preset_state()") < body.index("st.segmented_control(")


def test_render_workbench_builds_form_before_capturing_preset_state() -> None:
    func = _function_node("_render_workbench")
    call_names: list[str] = []
    user_preset_call: ast.Call | None = None

    for node in ast.walk(func):
        if isinstance(node, ast.Call):
            target = node.func
            if isinstance(target, ast.Name):
                call_names.append(target.id)
                if target.id == "_render_user_preset_bar":
                    user_preset_call = node

    assert "_build_launch_spec" in call_names
    assert "_render_user_preset_bar" in call_names
    assert call_names.index("_build_launch_spec") < call_names.index("_render_user_preset_bar")
    assert user_preset_call is not None
    keyword_names = {keyword.arg for keyword in user_preset_call.keywords}
    assert "current_ui_state" in keyword_names
    current_state_keyword = next(keyword for keyword in user_preset_call.keywords if keyword.arg == "current_ui_state")
    assert isinstance(current_state_keyword.value, ast.Call)
    assert isinstance(current_state_keyword.value.func, ast.Name)
    assert current_state_keyword.value.func.id == "_capture_ui_preset_state"


def test_apply_ui_preset_state_resets_form_defaults_and_clears_missing_advanced_keys() -> None:
    source = APP_PATH.read_text(encoding="utf-8")
    func = _function_node("_apply_ui_preset_state")
    lines = source.splitlines()
    body = "\n".join(lines[func.lineno - 1 : func.end_lineno])

    assert "_default_launch_form_state()" in body
    assert "_sanitize_persisted_ui_state(ui_state)" in body
    assert "if key in NAVIGATION_UI_KEYS:" in body
    assert "key.startswith(PERSISTED_UI_PREFIXES)" in body
    assert "key not in sanitized" in body


def test_apply_recipe_resets_launch_form_state_before_setting_recipe_values() -> None:
    source = APP_PATH.read_text(encoding="utf-8")
    func = _function_node("_apply_recipe")
    lines = source.splitlines()
    body = "\n".join(lines[func.lineno - 1 : func.end_lineno])

    assert "_default_launch_form_state()" in body
    assert "key.startswith(PERSISTED_UI_PREFIXES)" in body
    assert 'st.session_state["launch_runner_raw"]' not in body
    assert 'st.session_state["launch_run_final_raw"]' not in body


def test_apply_button_queues_pending_ui_state_instead_of_mutating_widgets_directly() -> None:
    source = APP_PATH.read_text(encoding="utf-8")
    assert "_queue_ui_preset_state(cast(dict[str, Any], selected[\"ui_state\"]))" in source
    assert "_apply_ui_preset_state(cast(dict[str, Any], selected[\"ui_state\"]))" not in source


def test_resume_confirmation_branch_launches_with_resume_enabled() -> None:
    source = APP_PATH.read_text(encoding="utf-8")
    dialog = _function_node("_render_launch_resume_confirmation_dialog")
    lines = source.splitlines()
    body = "\n".join(lines[dialog.lineno - 1 : dialog.end_lineno])

    assert "_queue_ui_state_updates({\"launch_resume\": True})" in body
    assert "_capture_ui_preset_state()" in body
    assert "ui_state[\"launch_resume\"] = True" in body
    assert "_launch_or_request_review(" in body
    assert "replace(spec, resume=True)" in body
    assert "resume_reviewed=True" in body


def test_clean_launch_path_queues_runner_side_cleanup_before_launching() -> None:
    source = APP_PATH.read_text(encoding="utf-8")
    helper = _function_node("_start_clean_dashboard_run")
    lines = source.splitlines()
    body = "\n".join(lines[helper.lineno - 1 : helper.end_lineno])

    assert "preview_stage_reset(stage_tokens)" in body
    assert "clean_paths=tuple(str(path) for path in clean_targets)" in body
    assert "_capture_ui_preset_state()" in body
    assert "ui_state[\"launch_resume\"] = False" in body
    assert "_launch_or_request_review(" in body
    assert "clean_spec," in body
    assert "ui_state_override=ui_state" in body
    assert "resume_reviewed=True" in body
    assert "config_already_materialized=config_already_materialized" in body

    dialog = _function_node("_render_launch_resume_confirmation_dialog")
    dialog_body = "\n".join(lines[dialog.lineno - 1 : dialog.end_lineno])
    assert "plan_stage_reset_scope(spec.normalized_stage_ids(), modes=spec.normalized_modes(), ablation=spec.ablation)" in dialog_body
    assert "_queue_clean_scope_confirmation(" in dialog_body
    assert "config_already_materialized=config_already_materialized" in dialog_body
    assert "_start_clean_dashboard_run(spec)" not in dialog_body

    clean_dialog = _function_node("_launch_clean_scope_confirmation_dialog")
    clean_dialog_body = "\n".join(lines[clean_dialog.lineno - 1 : clean_dialog.end_lineno])
    assert "_clean_confirmation_remaining(payload, st.session_state)" in clean_dialog_body
    assert "disabled=remaining > 0" in clean_dialog_body
    assert "_start_clean_dashboard_run(" in clean_dialog_body
    assert "clean_targets=all_clean_targets" in clean_dialog_body
    assert "ui_state_override=stored_ui_state" in clean_dialog_body
    assert "config_already_materialized=config_already_materialized" in clean_dialog_body


def test_stop_run_confirmation_uses_single_immediate_action_row() -> None:
    source = APP_PATH.read_text(encoding="utf-8")
    dialog = _function_node("_stop_run_confirmation_dialog")
    lines = source.splitlines()
    body = "\n".join(lines[dialog.lineno - 1 : dialog.end_lineno])

    assert "text_input" not in body
    assert "STOP RUN" not in body
    assert "@st.fragment" not in body
    assert "Stop active run now" in body
    assert "disabled=not running_now" in body
