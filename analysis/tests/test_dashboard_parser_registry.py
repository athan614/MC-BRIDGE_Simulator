"""Tests for dashboard-to-CLI parser registration and option discovery."""

from analysis.dashboard.parser_registry import STAGE_TO_LAUNCH_PASSTHROUGH_PARSER_KEY, load_parser


def test_dashboard_registry_loads_master_parser() -> None:
    parser = load_parser("master")

    assert parser is not None
    option_strings = {
        option
        for action in parser._actions
        for option in getattr(action, "option_strings", ())
    }
    assert "--ablation-parallel" in option_strings
    assert "--shared-pool" in option_strings


def test_dashboard_registry_loads_stage_wrapper_parsers() -> None:
    stage8 = load_parser("stage8")
    stage9 = load_parser("stage9")

    assert stage8 is not None
    assert stage9 is not None

    stage8_option_strings = {
        option
        for action in stage8._actions
        for option in getattr(action, "option_strings", ())
    }
    stage9_option_strings = {
        option
        for action in stage9._actions
        for option in getattr(action, "option_strings", ())
    }

    assert "--target-ser" in stage8_option_strings
    assert "--logdir" not in stage8_option_strings
    assert "--anchor-nm-policy" in stage9_option_strings
    assert "--fixed-nm" in stage9_option_strings
    assert "--ts-grid" in stage9_option_strings


def test_dashboard_launch_passthrough_mapping_matches_supported_stage_raw_cli() -> None:
    assert STAGE_TO_LAUNCH_PASSTHROUGH_PARSER_KEY == {
        8: "stage8",
        9: "stage9",
        10: "stage10",
        11: "stage11",
    }
