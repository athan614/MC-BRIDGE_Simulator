"""Tests for channel-profile plot inputs, labels, and output selection."""

from __future__ import annotations

from analysis.plots import plot_channel_profiles as plots


def test_two_species_modes_do_not_use_single_physical_plot_scenario() -> None:
    for mode in ("MoSK", "Hybrid"):
        scenarios = plots._scenarios_for_mode(mode)
        assert all(profile != "single" for profile, *_ in scenarios)


def test_csk_keeps_single_physical_plot_scenario() -> None:
    scenarios = plots._scenarios_for_mode("CSK")
    assert any(profile == "single" for profile, *_ in scenarios)
