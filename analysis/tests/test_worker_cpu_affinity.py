"""Pool workers pin themselves to P-cores only when the run left the CPU choice to them."""

from __future__ import annotations

import os
from types import SimpleNamespace
from typing import Optional

import pytest

import analysis
from analysis import core_analysis_backend as core

P_CORES = list(range(16))
LOGICAL_CPUS = 32


class _FakeProcess:
    def __init__(self, affinity: list[int]) -> None:
        self.affinity = list(affinity)
        self.set_calls: list[list[int]] = []

    def cpu_affinity(self, cpus: Optional[list[int]] = None):
        if cpus is None:
            return list(self.affinity)
        self.set_calls.append(list(cpus))
        self.affinity = list(cpus)
        return None


def _start_worker(monkeypatch: pytest.MonkeyPatch, inherited: list[int]) -> _FakeProcess:
    process = _FakeProcess(inherited)
    fake_psutil = SimpleNamespace(
        Process=lambda: process,
        cpu_count=lambda logical=True: LOGICAL_CPUS if logical else LOGICAL_CPUS // 2,
    )
    profile = SimpleNamespace(p_core_cpu_ids=tuple(P_CORES))
    fake_os = SimpleNamespace(name="nt", environ=os.environ, getpid=os.getpid)
    monkeypatch.setattr(core, "psutil", fake_psutil)
    monkeypatch.setattr(core, "os", fake_os)
    monkeypatch.setattr(core, "_intel_hybrid_p_core_profile", lambda: profile)
    monkeypatch.setattr(core, "_env_lod_debug_enabled", lambda: False)
    core.worker_init()
    return process


@pytest.fixture(autouse=True)
def _no_opt_out(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("MC_BRIDGE_KEEP_CPU_AFFINITY", raising=False)
    monkeypatch.delenv(core.KEEP_CPU_AFFINITY_ENV, raising=False)


def test_unrestricted_worker_is_pinned_to_p_cores(monkeypatch: pytest.MonkeyPatch) -> None:
    process = _start_worker(monkeypatch, list(range(LOGICAL_CPUS)))

    assert process.set_calls == [P_CORES]


def test_inherited_restriction_is_kept(monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    inherited = list(range(4, LOGICAL_CPUS))

    process = _start_worker(monkeypatch, inherited)

    assert process.set_calls == []
    assert process.affinity == inherited
    assert "keeping inherited CPU affinity" in capsys.readouterr().out


@pytest.mark.parametrize("value", ["1", "true", "yes"])
def test_opt_out_keeps_an_unrestricted_affinity(monkeypatch: pytest.MonkeyPatch, value: str) -> None:
    monkeypatch.setenv(core.KEEP_CPU_AFFINITY_ENV, value)

    process = _start_worker(monkeypatch, list(range(LOGICAL_CPUS)))

    assert process.set_calls == []


@pytest.mark.parametrize("value", ["0", "false", ""])
def test_opt_out_switched_off_keeps_the_default(monkeypatch: pytest.MonkeyPatch, value: str) -> None:
    monkeypatch.setenv(core.KEEP_CPU_AFFINITY_ENV, value)

    process = _start_worker(monkeypatch, list(range(LOGICAL_CPUS)))

    assert process.set_calls == [P_CORES]


def test_public_opt_out_name_is_mirrored(monkeypatch: pytest.MonkeyPatch) -> None:
    # Record the internal name as absent so that the mirrored value is removed afterwards.
    monkeypatch.setenv(core.KEEP_CPU_AFFINITY_ENV, "0")
    monkeypatch.delenv(core.KEEP_CPU_AFFINITY_ENV)
    monkeypatch.setenv("MC_BRIDGE_KEEP_CPU_AFFINITY", "1")
    analysis._install_environment_aliases()
    assert os.environ[core.KEEP_CPU_AFFINITY_ENV] == "1"

    process = _start_worker(monkeypatch, list(range(LOGICAL_CPUS)))

    assert process.set_calls == []
