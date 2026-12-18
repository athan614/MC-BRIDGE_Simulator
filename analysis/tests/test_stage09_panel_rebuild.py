"""Stage 9: the SNR panel step rebuilds its figures whenever it runs."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import List

from analysis.stages import stage09_ts_suite


class _PanelContext:
    def __init__(self, results_dir: Path) -> None:
        self.args = SimpleNamespace(ablation="off", distances=())
        self.results_dir = results_dir
        self.mode_list = ["MoSK"]
        self.isi_states = [False]
        self.use_isi_suffix = False
        self.commands: List[List[str]] = []
        self.done: set = set()

    def has_step(self, step_key: str) -> bool:
        return step_key == "snr_panels"

    def ensure_not_cancelled(self, step_key: str, message: str) -> None:
        return None

    def step_done(self, step_key: str) -> bool:
        return step_key in self.done

    def mark_done(self, step_key: str) -> None:
        self.done.add(step_key)

    def complete_step(self, step_key: str) -> None:
        return None

    def run_command(self, step_key: str, cmd: List[str], *, cancel_message: str = "") -> int:
        self.commands.append(list(cmd))
        return 0


def test_panel_step_rebuilds_existing_panel_figures(tmp_path: Path) -> None:
    context = _PanelContext(tmp_path)

    stage09_ts_suite.execute(context, backend=None)

    panel_commands = [cmd for cmd in context.commands if "analysis/plots/plot_snr_panels.py" in cmd]
    assert len(panel_commands) == 1
    assert "--force" in panel_commands[0]
