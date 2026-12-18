"""Stage 9: order of the Ts children when the anchor is calibrated by a LoD search."""

from __future__ import annotations

import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, List

import pandas as pd

from analysis.stages import stage09_ts_suite
from src.mc_channel.transport import TRANSPORT_MODEL_VERSION
from src.mc_receiver.noise import ELECTRICAL_NOISE_MODEL_VERSION
from src.pipeline import RNG_STREAM_SCHEMA_VERSION


def _model_versions() -> Dict[str, str]:
    return {
        "transport_model_version": TRANSPORT_MODEL_VERSION,
        "electrical_noise_model_version": ELECTRICAL_NOISE_MODEL_VERSION,
        "rng_stream_schema_version": RNG_STREAM_SCHEMA_VERSION,
    }


def _option(cmd: List[str], option: str) -> str:
    return cmd[cmd.index(option) + 1]


class _TsJobContext:
    """Records when each Ts child starts and ends; the first multiplier writes its part table."""

    def __init__(self, args: SimpleNamespace, leader_source: str) -> None:
        self.args = args
        self.mode_list = ["MoSK"]
        self.isi_states = [False]
        self.use_isi_suffix = False
        self.leader_source = leader_source
        self.events: List[tuple] = []
        self.running = 0
        self.max_running = 0
        self._lock = threading.Lock()

    def run_tracked(self, cmd: List[str]) -> int:
        multiplier = _option(cmd, "--ts-grid")
        with self._lock:
            self.running += 1
            self.max_running = max(self.max_running, self.running)
            self.events.append(("start", multiplier))
        time.sleep(0.3)
        if multiplier == "1x":
            part = Path(_option(cmd, "--output-dir")) / f"snr_vs_ts_mosk{_option(cmd, '--suffix')}.csv"
            part.parent.mkdir(parents=True, exist_ok=True)
            pd.DataFrame(
                [{"Ts_multiplier": 1.0, "Nm_per_symbol": 9012, "anchor_nm_source": self.leader_source, **_model_versions()}]
            ).to_csv(part, index=False)
        with self._lock:
            self.running -= 1
            self.events.append(("end", multiplier))
        return 0

    def handle_rc(self, step_key: str, rc: int, *, cancel_message: str = "") -> int:
        if rc != 0:
            raise SystemExit(rc)
        return rc

    def run_command(self, step_key: str, cmd: List[str], *, cancel_message: str = "") -> int:
        return self.handle_rc(step_key, self.run_tracked(cmd))


def _ts_args(policy: str, ts_grid: str = "1x,2x,5x") -> SimpleNamespace:
    return SimpleNamespace(
        ablation="off",
        anchor_nm_policy=policy,
        correlation_mode="legacy",
        distances=(),
        fixed_nm=2000.0 if policy == "fixed" else None,
        resume=False,
        reset=False,
        progress="none",
        logdir=None,
        no_log=True,
        fsync_logs=False,
        stage9_extra_args="",
        ts_grid=ts_grid,
        ts_parallel=3,
        isi_ablation="off",
        isi_parallel=False,
    )


def _run_jobs(tmp_path: Path, policy: str, leader_source: str = "calibrated") -> _TsJobContext:
    context = _TsJobContext(_ts_args(policy), leader_source)
    jobs, _ = stage09_ts_suite._build_ts_jobs(context, backend=None, stage09_parts_dir=tmp_path / "stage09_parts")
    assert [_option(cmd, "--ts-grid") for cmd in jobs] == ["1x", "2x", "5x"]
    stage09_ts_suite._run_ts_jobs(context, jobs)
    return context


def test_calibrated_anchor_first_multiplier_runs_alone_then_others_together(tmp_path: Path) -> None:
    context = _run_jobs(tmp_path, "calibrate", leader_source="calibrated")

    first_follower_start = min(i for i, event in enumerate(context.events) if event[0] == "start" and event[1] != "1x")
    assert context.events.index(("end", "1x")) < first_follower_start
    assert sorted(event[1] for event in context.events if event[0] == "start") == ["1x", "2x", "5x"]
    # Once the anchor is stored, the other multipliers still run side by side.
    assert context.max_running == 2


def test_calibrated_anchor_not_stored_runs_others_one_at_a_time(tmp_path: Path) -> None:
    context = _run_jobs(tmp_path, "calibrate", leader_source="config")

    assert context.events.index(("end", "1x")) < context.events.index(("start", "2x"))
    assert context.max_running == 1
    assert [event[1] for event in context.events if event[0] == "start"] == ["1x", "2x", "5x"]


def test_fixed_anchor_children_still_start_together(tmp_path: Path) -> None:
    context = _run_jobs(tmp_path, "fixed")

    assert context.max_running == 3
