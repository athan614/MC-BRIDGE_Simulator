"""Tests for CPU topology detection and worker recommendations."""

from analysis.dashboard import cpu_detection


class _DummyProcess:
    def __init__(self, affinity: list[int]) -> None:
        self._affinity = affinity

    def cpu_affinity(self) -> list[int]:
        return list(self._affinity)


def _mock_cpu_counts(logical: int, physical: int):
    def _cpu_count(*, logical: bool = True):
        return logical and logical_threads or physical_cores

    logical_threads = int(logical)
    physical_cores = int(physical)

    def _wrapped(*args, **kwargs):
        use_logical = kwargs.get("logical", True)
        return logical_threads if use_logical else physical_cores

    return _wrapped


def test_detect_cpu_profile_uses_validated_policy(monkeypatch) -> None:
    cpu_detection.detect_cpu_profile.cache_clear()
    monkeypatch.setattr(cpu_detection.psutil, "cpu_count", _mock_cpu_counts(32, 24))
    monkeypatch.setattr(cpu_detection.psutil, "Process", lambda: _DummyProcess(list(range(32))))
    monkeypatch.setattr(cpu_detection, "_read_windows_registry_cpu_name", lambda: "Intel(R) Core(TM) i9-14900K")
    monkeypatch.setattr(cpu_detection, "_read_windows_env_cpu_name", lambda: None)
    monkeypatch.setattr(cpu_detection, "_windows_core_topology_entries", lambda: ())

    profile = cpu_detection.detect_cpu_profile()

    assert profile.model_name == "Intel(R) Core(TM) i9-14900K"
    assert profile.policy_key == "intel_i9_14900k"
    assert profile.detection_confidence == "validated"
    assert profile.p_core_threads == 16
    assert profile.p_core_cpu_ids == tuple(range(16))
    assert cpu_detection.recommended_workers(profile, "normal") == 12


def test_recommended_stage9_ts_parallel_tracks_existing_performance_modes() -> None:
    profile = cpu_detection.CPUProfile(
        model_name="Synthetic hybrid CPU",
        logical_threads=32,
        physical_cores=24,
        available_threads=32,
        p_core_threads=16,
    )

    assert cpu_detection.recommended_stage9_ts_parallel(profile, "normal") == 4
    assert cpu_detection.recommended_stage9_ts_parallel(profile, "beast") == 8
    assert cpu_detection.recommended_stage9_ts_parallel(profile, "extreme") == 16
    assert cpu_detection.recommended_stage9_ts_parallel(profile, "custom", custom_workers=10) == 10
    assert cpu_detection.recommended_stage9_ts_parallel(None, "normal") == cpu_detection.STAGE9_TS_PARALLEL_FALLBACK


def test_detect_cpu_profile_uses_windows_topology_when_policy_unknown(monkeypatch) -> None:
    cpu_detection.detect_cpu_profile.cache_clear()
    monkeypatch.setattr(cpu_detection.psutil, "cpu_count", _mock_cpu_counts(20, 14))
    monkeypatch.setattr(cpu_detection.psutil, "Process", lambda: _DummyProcess(list(range(20))))
    monkeypatch.setattr(cpu_detection, "_read_windows_registry_cpu_name", lambda: "Intel(R) Core(TM) Ultra 9 Engineering Sample")
    monkeypatch.setattr(cpu_detection, "_read_windows_env_cpu_name", lambda: None)
    monkeypatch.setattr(
        cpu_detection,
        "_windows_core_topology_entries",
        lambda: (
            cpu_detection.CoreTopologyEntry(efficiency_class=8, logical_threads=2, smt_enabled=True, logical_cpu_ids=(0, 1)),
            cpu_detection.CoreTopologyEntry(efficiency_class=8, logical_threads=2, smt_enabled=True, logical_cpu_ids=(2, 3)),
            cpu_detection.CoreTopologyEntry(efficiency_class=4, logical_threads=1, smt_enabled=False, logical_cpu_ids=(4,)),
            cpu_detection.CoreTopologyEntry(efficiency_class=4, logical_threads=1, smt_enabled=False, logical_cpu_ids=(5,)),
        ),
    )

    profile = cpu_detection.detect_cpu_profile()

    assert profile.policy_key is None
    assert profile.detection_confidence == "topology"
    assert profile.p_core_threads == 4
    assert profile.p_core_cpu_ids == (0, 1, 2, 3)
    assert profile.efficiency_classes == (4, 8)
    assert cpu_detection.recommended_workers(profile, "beast") == 2


def test_detect_cpu_profile_matches_amd_family_policy(monkeypatch) -> None:
    cpu_detection.detect_cpu_profile.cache_clear()
    monkeypatch.setattr(cpu_detection.psutil, "cpu_count", _mock_cpu_counts(32, 16))
    monkeypatch.setattr(cpu_detection.psutil, "Process", lambda: _DummyProcess(list(range(32))))
    monkeypatch.setattr(cpu_detection, "_read_windows_registry_cpu_name", lambda: "AMD Ryzen 9 7950X 16-Core Processor")
    monkeypatch.setattr(cpu_detection, "_read_windows_env_cpu_name", lambda: None)
    monkeypatch.setattr(cpu_detection, "_windows_core_topology_entries", lambda: ())

    profile = cpu_detection.detect_cpu_profile()

    assert profile.policy_key == "amd_ryzen"
    assert profile.policy_tier == "family"
    assert profile.detection_confidence == "family"
    assert cpu_detection.recommended_workers(profile, "normal") == 14
    assert cpu_detection.recommended_workers(profile, "beast") == 16
    assert cpu_detection.recommended_workers(profile, "extreme") == 32


def test_detect_cpu_profile_matches_older_intel_family_policy(monkeypatch) -> None:
    cpu_detection.detect_cpu_profile.cache_clear()
    monkeypatch.setattr(cpu_detection.psutil, "cpu_count", _mock_cpu_counts(16, 8))
    monkeypatch.setattr(cpu_detection.psutil, "Process", lambda: _DummyProcess(list(range(16))))
    monkeypatch.setattr(cpu_detection, "_read_windows_registry_cpu_name", lambda: "Intel(R) Core(TM) i7-10700K CPU @ 3.80GHz")
    monkeypatch.setattr(cpu_detection, "_read_windows_env_cpu_name", lambda: None)
    monkeypatch.setattr(cpu_detection, "_windows_core_topology_entries", lambda: ())

    profile = cpu_detection.detect_cpu_profile()

    assert profile.policy_key == "intel_legacy_core"
    assert profile.policy_tier == "family"
    assert profile.detection_confidence == "family"
    assert cpu_detection.recommended_workers(profile, "normal") == 6
    assert cpu_detection.recommended_workers(profile, "beast") == 8
    assert cpu_detection.recommended_workers(profile, "extreme") == 16


def test_detect_cpu_profile_matches_arm_family_policy(monkeypatch) -> None:
    cpu_detection.detect_cpu_profile.cache_clear()
    monkeypatch.setattr(cpu_detection.psutil, "cpu_count", _mock_cpu_counts(12, 12))
    monkeypatch.setattr(cpu_detection.psutil, "Process", lambda: _DummyProcess(list(range(12))))
    monkeypatch.setattr(cpu_detection, "_read_windows_registry_cpu_name", lambda: "Qualcomm Snapdragon X Elite")
    monkeypatch.setattr(cpu_detection, "_read_windows_env_cpu_name", lambda: None)
    monkeypatch.setattr(cpu_detection, "_windows_core_topology_entries", lambda: ())

    profile = cpu_detection.detect_cpu_profile()

    assert profile.policy_key == "arm_windows"
    assert profile.policy_tier == "family"
    assert profile.detection_confidence == "family"
    assert cpu_detection.recommended_workers(profile, "normal") == 10
    assert cpu_detection.recommended_workers(profile, "beast") == 11
    assert cpu_detection.recommended_workers(profile, "extreme") == 12
