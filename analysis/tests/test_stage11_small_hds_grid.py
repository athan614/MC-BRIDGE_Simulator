"""Stage 11 figure: a decision-surface grid smaller than two by two must not stop the script.

Stage 02B writes one molecule count per distance after a finished LoD search, so a run with
one distance leaves a grid of one row. The surface panel then falls back to the component
curves, as it does when the grid table is absent.
"""

from __future__ import annotations

import sys

import pandas as pd
import pytest

from analysis.plots import plot_hybrid_multidim_benchmarks as figure_script


def _grid(points):
    return pd.DataFrame(
        [
            {
                "distance_um": distance,
                "pipeline.Nm_per_symbol": nm,
                "ser": ser,
                "mosk_ser": ser / 2,
                "csk_ser": ser / 2,
                "num_runs": 2,
                "use_ctrl": True,
            }
            for distance, nm, ser in points
        ]
    )


def _ser_table():
    return pd.DataFrame(
        {
            "pipeline_Nm_per_symbol": [3000.0, 8000.0],
            "ser": [0.5, 0.2],
            "mosk_ser": [0.4, 0.15],
            "csk_ser": [0.1, 0.05],
            "num_runs": [2, 2],
            "sequence_length": [10, 10],
        }
    )


SMALL_GRIDS = {
    "one_point": [(25.0, 79771.0, 0.005)],
    "one_distance_two_counts": [(25.0, 79771.0, 0.005), (25.0, 120000.0, 0.001)],
    "two_distances_one_count": [(25.0, 79771.0, 0.005), (30.0, 79771.0, 0.05)],
    # the shape Stage 02B writes for several distances: one molecule count per distance
    "two_distances_one_count_each": [(25.0, 79771.0, 0.005), (30.0, 120000.0, 0.008)],
    "three_distances_one_count_each": [(25.0, 79771.0, 0.005), (30.0, 120000.0, 0.008), (35.0, 150000.0, 0.009)],
}


def _run(tmp_path, monkeypatch, grid_points, *, with_ser_table):
    data_dir = tmp_path / "results" / "data"
    data_dir.mkdir(parents=True)
    _grid(grid_points).to_csv(data_dir / "hybrid_hds_grid.csv", index=False)
    if with_ser_table:
        _ser_table().to_csv(data_dir / "ser_vs_nm_hybrid.csv", index=False)
    monkeypatch.setattr(figure_script, "project_root", tmp_path)
    monkeypatch.setattr(sys, "argv", ["plot_hybrid_multidim_benchmarks.py"])
    figure_script.main()
    return tmp_path / "results" / "figures" / "fig_hybrid_multidim_benchmarks.png"


@pytest.mark.parametrize("name", sorted(SMALL_GRIDS))
def test_small_decision_grid_does_not_stop_the_figure(name, tmp_path, monkeypatch, capsys):
    figure = _run(tmp_path, monkeypatch, SMALL_GRIDS[name], with_ser_table=False)

    out = capsys.readouterr().out
    assert figure.is_file()
    assert "hybrid_hds_grid.csv gives no surface" in out
    assert "panel (A) stays empty" in out
    assert "Using 2D HDS grid" not in out


def test_small_decision_grid_falls_back_to_component_curves(tmp_path, monkeypatch, capsys):
    figure = _run(tmp_path, monkeypatch, SMALL_GRIDS["one_point"], with_ser_table=True)

    out = capsys.readouterr().out
    assert figure.is_file()
    assert "found 1 distance(s), 1 molecule count(s)" in out
    assert "panel (A) shows the component curves of ser_vs_nm_hybrid.csv instead" in out


def test_grid_with_one_empty_cell_is_still_drawn_as_a_surface(tmp_path, monkeypatch, capsys):
    """One distance with two counts and one count with two distances are enough for the surface."""
    points = [(25.0, 79771.0, 0.005), (25.0, 120000.0, 0.001), (30.0, 79771.0, 0.05)]
    figure = _run(tmp_path, monkeypatch, points, with_ser_table=False)

    out = capsys.readouterr().out
    assert figure.is_file()
    assert "Using 2D HDS grid" in out
    assert "gives no surface" not in out


def test_two_by_two_decision_grid_is_still_drawn_as_a_surface(tmp_path, monkeypatch, capsys):
    points = [(25.0, 79771.0, 0.005), (25.0, 120000.0, 0.001), (30.0, 79771.0, 0.05), (30.0, 120000.0, 0.008)]
    figure = _run(tmp_path, monkeypatch, points, with_ser_table=False)

    out = capsys.readouterr().out
    assert figure.is_file()
    assert "Using 2D HDS grid" in out
    assert "gives no surface" not in out
