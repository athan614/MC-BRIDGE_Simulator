"""Tests for stage and scenario selection normalization."""

import pytest

from analysis.services import selection


def test_parse_modes_list_supports_csv_and_dedupes() -> None:
    assert selection.parse_modes_list(["MoSK,CSK", "Hybrid", "CSK"]) == ["MoSK", "CSK", "Hybrid"]


def test_parse_stage_selection_supports_aliases() -> None:
    stages = selection.parse_stage_selection(
        "ser,capacity",
        alias_map=selection.RELEASE_STAGE_ALIAS_MAP,
        all_stages=range(1, 13),
    )
    assert stages == {1, 10}


def test_resolve_ts_distances_prefers_mode_specific_override() -> None:
    specs = ["MoSK=25,35", "ALL=50"]
    assert selection.resolve_ts_distances("MoSK", specs) == [25.0, 35.0]
    assert selection.resolve_ts_distances("CSK", specs) == [50.0]


@pytest.mark.parametrize("spec", ["-25", "0", "25.9", "nan", "inf"])
def test_parse_distance_overrides_rejects_invalid_integer_geometry(spec: str) -> None:
    with pytest.raises(ValueError):
        selection.parse_distance_overrides([f"Hybrid={spec}"])


def test_parse_distance_overrides_float_rejects_nonpositive_but_allows_fractional() -> None:
    assert selection.parse_distance_overrides_float(["Hybrid=25.5"]) == {"HYBRID": [25.5]}
    with pytest.raises(ValueError):
        selection.parse_distance_overrides_float(["Hybrid=0"])


def test_parse_distance_overrides_rejects_unknown_mode_labels() -> None:
    with pytest.raises(ValueError, match="Unsupported mode"):
        selection.parse_distance_overrides(["Hybrd=25"])
    with pytest.raises(ValueError, match="Unsupported mode"):
        selection.parse_distance_overrides_float(["Moskk=25.5"])
    with pytest.raises(ValueError, match="Unsupported mode"):
        selection.parse_distance_overrides_float(["Moskk="])


def test_parse_distance_overrides_float_rejects_empty_distance_lists() -> None:
    with pytest.raises(ValueError, match="did not provide any numeric distances"):
        selection.parse_distance_overrides_float(["Hybrid="])


@pytest.mark.parametrize("spec", ["100.5", "nan", "inf", "0", "-10"])
def test_parse_nm_grid_spec_rejects_invalid_molecule_counts(spec: str) -> None:
    with pytest.raises(ValueError):
        selection.parse_nm_grid_spec(spec)
