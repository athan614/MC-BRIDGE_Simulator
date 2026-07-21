"""Detect CPU topology and derive conservative dashboard worker budgets.

Validated model policies are explicit and auditable; unknown processors fall back
to topology- and affinity-aware heuristics. Add model-specific policies only when
their worker limits have been measured on the named hardware.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import ctypes
import os
import platform
from typing import Sequence

import psutil

STAGE9_TS_PARALLEL_FALLBACK = 4
STAGE9_TS_PARALLEL_NORMAL_CAP = 4
STAGE9_TS_PARALLEL_HIGH_CAP = 8


HYBRID_TOPOLOGY_HINTS: dict[tuple[int, int], int] = {
    (32, 24): 16,
    (24, 16): 16,
}


@dataclass(frozen=True)
class CPUPerformancePolicy:
    """Measured worker limits for one explicitly validated CPU model."""
    key: str
    display_name: str
    match_tokens: tuple[str, ...]
    p_core_threads: int
    normal_workers: int
    high_workers: int
    maximum_workers: int


@dataclass(frozen=True)
class CPUFamilyPolicy:
    """Conservative scheduling policy for a recognized processor family."""
    key: str
    display_name: str
    match_tokens: tuple[str, ...]
    scheduling_class: str
    detail: str
    require_all_tokens: bool = False


VALIDATED_CPU_POLICIES: tuple[CPUPerformancePolicy, ...] = (
    CPUPerformancePolicy(
        key="intel_i9_13950hx",
        display_name="Intel Core i9-13950HX",
        match_tokens=("13950HX",),
        p_core_threads=16,
        normal_workers=12,
        high_workers=14,
        maximum_workers=16,
    ),
    CPUPerformancePolicy(
        key="intel_i9_14900ks",
        display_name="Intel Core i9-14900KS",
        match_tokens=("14900KS",),
        p_core_threads=16,
        normal_workers=12,
        high_workers=14,
        maximum_workers=16,
    ),
    CPUPerformancePolicy(
        key="intel_i9_14900k",
        display_name="Intel Core i9-14900K",
        match_tokens=("14900K",),
        p_core_threads=16,
        normal_workers=12,
        high_workers=14,
        maximum_workers=16,
    ),
    CPUPerformancePolicy(
        key="intel_i9_12900k",
        display_name="Intel Core i9-12900K",
        match_tokens=("12900K",),
        p_core_threads=16,
        normal_workers=12,
        high_workers=14,
        maximum_workers=16,
    ),
)


FAMILY_CPU_POLICIES: tuple[CPUFamilyPolicy, ...] = (
    CPUFamilyPolicy(
        key="amd_ryzen",
        display_name="AMD Ryzen family",
        match_tokens=("AMD RYZEN",),
        scheduling_class="smt_general",
        detail="Matched the AMD Ryzen family and is using an SMT-aware family scheduling policy.",
    ),
    CPUFamilyPolicy(
        key="amd_threadripper",
        display_name="AMD Ryzen Threadripper family",
        match_tokens=("THREADRIPPER",),
        scheduling_class="smt_general",
        detail="Matched the AMD Threadripper family and is using a family-level workstation scheduling policy.",
    ),
    CPUFamilyPolicy(
        key="amd_epyc",
        display_name="AMD EPYC family",
        match_tokens=("AMD EPYC", " EPYC "),
        scheduling_class="smt_general",
        detail="Matched the AMD EPYC family and is using a conservative server-class scheduling policy.",
    ),
    CPUFamilyPolicy(
        key="intel_legacy_core",
        display_name="Intel Core family",
        match_tokens=("INTEL", "CORE(TM)"),
        scheduling_class="smt_general",
        detail="Matched the Intel Core family without a validated hybrid-core profile, so an SMT-aware family policy is being used.",
        require_all_tokens=True,
    ),
    CPUFamilyPolicy(
        key="intel_xeon",
        display_name="Intel Xeon family",
        match_tokens=("INTEL", "XEON"),
        scheduling_class="smt_general",
        detail="Matched the Intel Xeon family and is using a conservative server-class scheduling policy.",
        require_all_tokens=True,
    ),
    CPUFamilyPolicy(
        key="arm_windows",
        display_name="Windows ARM family",
        match_tokens=("SNAPDRAGON", "MICROSOFT SQ", " CORTEX", "ARM"),
        scheduling_class="arm_general",
        detail="Matched an ARM-family CPU and is using a conservative logical-thread scheduling policy.",
    ),
    CPUFamilyPolicy(
        key="apple_silicon",
        display_name="Apple Silicon family",
        match_tokens=("APPLE M1", "APPLE M2", "APPLE M3", "APPLE M4"),
        scheduling_class="arm_general",
        detail="Matched the Apple Silicon family and is using a conservative logical-thread scheduling policy.",
    ),
)


@dataclass(frozen=True)
class CoreTopologyEntry:
    """One OS-reported physical-core relationship and its logical processors."""
    efficiency_class: int
    logical_threads: int
    smt_enabled: bool
    logical_cpu_ids: tuple[int, ...] = ()


@dataclass(frozen=True)
class CPUProfile:
    """Runtime topology and provenance used to justify worker recommendations."""
    model_name: str
    logical_threads: int
    physical_cores: int
    available_threads: int
    p_core_threads: int | None = None
    p_core_cpu_ids: tuple[int, ...] = ()
    efficiency_classes: tuple[int, ...] = ()
    detection_confidence: str = "fallback"
    detection_detail: str = "Generic fallback heuristic."
    policy_key: str | None = None
    policy_display_name: str | None = None
    policy_tier: str | None = None
    model_source: str = "runtime"
    topology_source: str = "runtime"

    @property
    def affinity_limited(self) -> bool:
        return self.available_threads < self.logical_threads

    @property
    def confidence_badge(self) -> str:
        mapping = {
            "validated": "Validated profile",
            "family": "Family policy",
            "topology": "OS topology detected",
            "heuristic": "Topology-inferred",
            "fallback": "Generic fallback",
        }
        return mapping.get(self.detection_confidence, self.detection_confidence.title())


@dataclass(frozen=True)
class PerformanceModeOption:
    """Dashboard-facing scheduling choice resolved from a CPU profile."""
    key: str
    label: str
    workers: int | None
    description: str
    detail: str


class _SystemLogicalProcessorInformationExHeader(ctypes.Structure):
    _fields_ = [
        ("Relationship", ctypes.c_uint32),
        ("Size", ctypes.c_uint32),
    ]


class _GroupAffinity(ctypes.Structure):
    _fields_ = [
        ("Mask", ctypes.c_size_t),
        ("Group", ctypes.c_uint16),
        ("Reserved", ctypes.c_uint16 * 3),
    ]


class _ProcessorRelationshipHeader(ctypes.Structure):
    _fields_ = [
        ("Flags", ctypes.c_ubyte),
        ("EfficiencyClass", ctypes.c_ubyte),
        ("Reserved", ctypes.c_ubyte * 20),
        ("GroupCount", ctypes.c_uint16),
    ]


def _platform_cpu_name_candidates() -> tuple[str, ...]:
    return (
        str(platform.processor() or "").strip(),
        str(platform.uname().processor or "").strip(),
        str(os.environ.get("PROCESSOR_IDENTIFIER", "")).strip(),
    )


def _normalize_cpu_name(raw_name: str) -> str:
    return " ".join(str(raw_name).replace("\x00", " ").split())


def _read_windows_registry_cpu_name() -> str | None:
    if os.name != "nt":
        return None
    try:
        import winreg
    except ImportError:
        return None

    try:
        with winreg.OpenKey(
            winreg.HKEY_LOCAL_MACHINE,
            r"HARDWARE\DESCRIPTION\System\CentralProcessor\0",
        ) as key:
            value, _ = winreg.QueryValueEx(key, "ProcessorNameString")
        name = _normalize_cpu_name(str(value))
        return name or None
    except OSError:
        return None


def _read_windows_env_cpu_name() -> str | None:
    for candidate in _platform_cpu_name_candidates():
        normalized = _normalize_cpu_name(candidate)
        if normalized and normalized.upper() not in {"AMD64", "X86_64"}:
            return normalized
    return None


def _match_validated_policy(cpu_name: str) -> CPUPerformancePolicy | None:
    upper_name = cpu_name.upper()
    for policy in VALIDATED_CPU_POLICIES:
        if any(token in upper_name for token in policy.match_tokens):
            return policy
    return None


def _match_family_policy(cpu_name: str) -> CPUFamilyPolicy | None:
    upper_name = cpu_name.upper()
    for policy in FAMILY_CPU_POLICIES:
        matched = (
            all(token in upper_name for token in policy.match_tokens)
            if policy.require_all_tokens
            else any(token in upper_name for token in policy.match_tokens)
        )
        if matched:
            return policy
    return None


def _bit_count(mask: int) -> int:
    return int(mask).bit_count()


def _mask_cpu_ids(mask: int, group: int) -> tuple[int, ...]:
    ids: list[int] = []
    bit_index = 0
    value = int(mask)
    while value:
        if value & 1:
            ids.append(int(group) * 64 + bit_index)
        value >>= 1
        bit_index += 1
    return tuple(ids)


def _windows_core_topology_entries() -> tuple[CoreTopologyEntry, ...]:
    if os.name != "nt":
        return ()

    relation_processor_core = 0
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    func = kernel32.GetLogicalProcessorInformationEx
    func.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32)]
    func.restype = ctypes.c_int

    required = ctypes.c_uint32(0)
    func(relation_processor_core, None, ctypes.byref(required))
    if required.value == 0:
        return ()

    buffer = ctypes.create_string_buffer(required.value)
    if not func(relation_processor_core, buffer, ctypes.byref(required)):
        return ()

    entries: list[CoreTopologyEntry] = []
    offset = 0
    base = ctypes.addressof(buffer)
    while offset < required.value:
        header = _SystemLogicalProcessorInformationExHeader.from_address(base + offset)
        if header.Size <= 0:
            break

        relationship = _ProcessorRelationshipHeader.from_address(base + offset + ctypes.sizeof(_SystemLogicalProcessorInformationExHeader))
        group_offset = (
            base
            + offset
            + ctypes.sizeof(_SystemLogicalProcessorInformationExHeader)
            + ctypes.sizeof(_ProcessorRelationshipHeader)
        )
        logical_threads = 0
        logical_cpu_ids: list[int] = []
        for idx in range(int(relationship.GroupCount)):
            group = _GroupAffinity.from_address(group_offset + idx * ctypes.sizeof(_GroupAffinity))
            logical_threads += _bit_count(group.Mask)
            logical_cpu_ids.extend(_mask_cpu_ids(group.Mask, group.Group))
        entries.append(
            CoreTopologyEntry(
                efficiency_class=int(relationship.EfficiencyClass),
                logical_threads=max(1, logical_threads),
                smt_enabled=bool(int(relationship.Flags) & 0x1),
                logical_cpu_ids=tuple(sorted(set(logical_cpu_ids))),
            )
        )
        offset += int(header.Size)

    return tuple(entries)


def _detect_p_core_threads_from_topology(entries: Sequence[CoreTopologyEntry]) -> tuple[int | None, tuple[int, ...], tuple[int, ...], str]:
    if not entries:
        return None, (), (), "runtime"

    efficiency_classes = tuple(sorted({int(entry.efficiency_class) for entry in entries}))
    if len(efficiency_classes) <= 1:
        return None, (), efficiency_classes, "runtime"

    top_class = max(efficiency_classes)
    p_core_entries = [entry for entry in entries if int(entry.efficiency_class) == top_class]
    p_core_threads = sum(entry.logical_threads for entry in p_core_entries)
    p_core_cpu_ids = tuple(sorted({cpu_id for entry in p_core_entries for cpu_id in entry.logical_cpu_ids}))
    return max(1, p_core_threads), p_core_cpu_ids, efficiency_classes, "windows_api"


def _topology_fallback_p_threads(logical_threads: int, physical_cores: int) -> int | None:
    return HYBRID_TOPOLOGY_HINTS.get((int(logical_threads), int(physical_cores)))


def _build_cpu_profile(
    *,
    model_name: str,
    model_source: str,
    logical_threads: int,
    physical_cores: int,
    available_threads: int,
    topology_entries: Sequence[CoreTopologyEntry],
) -> CPUProfile:
    validated_policy = _match_validated_policy(model_name)
    family_policy = None if validated_policy is not None else _match_family_policy(model_name)
    p_core_threads, p_core_cpu_ids, efficiency_classes, topology_source = _detect_p_core_threads_from_topology(topology_entries)
    confidence = "fallback"
    detail = "Using generic logical-thread fallback because no validated CPU profile or hybrid topology information was detected."
    policy_tier: str | None = None

    if validated_policy is not None:
        p_core_threads = min(validated_policy.p_core_threads, available_threads)
        confidence = "validated"
        detail = f"Matched validated CPU policy for {validated_policy.display_name}."
        policy_tier = "validated"
    elif p_core_threads is not None:
        p_core_threads = min(p_core_threads, available_threads)
        confidence = "topology"
        detail = "Derived high-performance core budget from Windows efficiency-class topology."
    elif family_policy is not None:
        confidence = "family"
        detail = family_policy.detail
        policy_tier = "family"
    else:
        fallback_threads = _topology_fallback_p_threads(logical_threads, physical_cores)
        if fallback_threads is not None:
            p_core_threads = min(fallback_threads, available_threads)
            confidence = "heuristic"
            detail = f"Inferred high-performance thread budget from the {logical_threads}/{physical_cores} thread/core topology."

    if not p_core_cpu_ids and validated_policy is not None and "INTEL" in model_name.upper() and p_core_threads is not None:
        p_core_cpu_ids = tuple(range(min(int(p_core_threads), int(available_threads))))

    return CPUProfile(
        model_name=model_name,
        logical_threads=logical_threads,
        physical_cores=physical_cores,
        available_threads=available_threads,
        p_core_threads=p_core_threads,
        p_core_cpu_ids=p_core_cpu_ids,
        efficiency_classes=efficiency_classes,
        detection_confidence=confidence,
        detection_detail=detail,
        policy_key=validated_policy.key if validated_policy is not None else (family_policy.key if policy_tier == "family" and family_policy is not None else None),
        policy_display_name=validated_policy.display_name if validated_policy is not None else (family_policy.display_name if policy_tier == "family" and family_policy is not None else None),
        policy_tier=policy_tier,
        model_source=model_source,
        topology_source=topology_source,
    )


@lru_cache(maxsize=1)
def detect_cpu_profile() -> CPUProfile:
    """Return a cached, affinity-aware CPU profile for scheduling decisions."""
    logical_threads = psutil.cpu_count(logical=True) or os.cpu_count() or 1
    physical_cores = psutil.cpu_count(logical=False) or logical_threads
    available_threads = logical_threads
    try:
        affinity = psutil.Process().cpu_affinity()
        if affinity:
            available_threads = min(logical_threads, len(affinity))
    except (AttributeError, NotImplementedError, psutil.AccessDenied):
        pass

    registry_name = _read_windows_registry_cpu_name()
    runtime_name = _read_windows_env_cpu_name()
    model_name = registry_name or runtime_name or f"{platform.machine() or 'Unknown'} CPU"
    topology_entries = _windows_core_topology_entries()
    model_source = "windows_registry" if registry_name else ("runtime" if runtime_name else "fallback")
    profile = _build_cpu_profile(
        model_name=model_name,
        model_source=model_source,
        logical_threads=logical_threads,
        physical_cores=physical_cores,
        available_threads=available_threads,
        topology_entries=topology_entries,
    )
    return CPUProfile(
        model_name=profile.model_name,
        logical_threads=profile.logical_threads,
        physical_cores=profile.physical_cores,
        available_threads=profile.available_threads,
        p_core_threads=profile.p_core_threads,
        p_core_cpu_ids=profile.p_core_cpu_ids,
        efficiency_classes=profile.efficiency_classes,
        detection_confidence=profile.detection_confidence,
        detection_detail=profile.detection_detail,
        policy_key=profile.policy_key,
        policy_display_name=profile.policy_display_name,
        policy_tier=profile.policy_tier,
        model_source=model_source,
        topology_source=profile.topology_source,
    )


def _family_policy_workers(profile: CPUProfile, policy: CPUFamilyPolicy, mode: str) -> int:
    if policy.scheduling_class == "arm_general":
        base = max(1, min(profile.available_threads, profile.logical_threads))
        if mode == "extreme":
            return base
        if mode == "beast":
            return max(1, base - 1)
        return max(1, base - 2)

    physical_budget = max(1, min(profile.physical_cores, profile.available_threads))
    if mode == "extreme":
        return max(1, min(profile.available_threads, profile.logical_threads))
    if mode == "beast":
        return physical_budget
    return max(1, physical_budget - (2 if physical_budget > 4 else 1))


def recommended_workers(profile: CPUProfile, mode: str) -> int:
    """Choose a bounded worker count for the requested performance mode."""
    if profile.policy_key is not None and profile.policy_tier == "validated":
        policy = next((candidate for candidate in VALIDATED_CPU_POLICIES if candidate.key == profile.policy_key), None)
        if policy is not None:
            if mode == "extreme":
                return min(policy.maximum_workers, profile.available_threads)
            if mode == "beast":
                return min(policy.high_workers, profile.available_threads)
            return min(policy.normal_workers, profile.available_threads)
    if profile.policy_key is not None and profile.policy_tier == "family":
        policy = next((candidate for candidate in FAMILY_CPU_POLICIES if candidate.key == profile.policy_key), None)
        if policy is not None:
            return _family_policy_workers(profile, policy, mode)

    if profile.p_core_threads is not None:
        base = max(1, min(profile.p_core_threads, profile.available_threads))
        if mode == "extreme":
            return base
        if mode == "beast":
            return max(1, base - 2)
        return max(1, base - 4)

    base = max(1, profile.available_threads)
    if mode == "extreme":
        return max(1, min(base, 32))
    if mode == "beast":
        return max(1, min(base - 2, 28))
    return max(1, min(base - 4, 24))


def recommended_stage9_ts_parallel(
    profile: CPUProfile | None,
    mode: str,
    *,
    custom_workers: int | None = None,
    fallback: int = STAGE9_TS_PARALLEL_FALLBACK,
) -> int:
    """Resolve the Stage 9 child-job fan-out from the existing performance mode."""

    safe_fallback = max(1, int(fallback or STAGE9_TS_PARALLEL_FALLBACK))
    mode_key = str(mode or "normal").strip().lower()
    try:
        if mode_key == "custom" or (
            custom_workers is not None and mode_key not in {"normal", "beast", "extreme"}
        ):
            workers = max(1, int(custom_workers)) if custom_workers is not None else safe_fallback
            if profile is not None:
                workers = min(workers, max(1, int(profile.available_threads)))
            return max(1, workers)
        if profile is None:
            return safe_fallback
        if mode_key == "extreme":
            return max(1, recommended_workers(profile, "extreme"))
        if mode_key == "beast":
            return max(1, min(STAGE9_TS_PARALLEL_HIGH_CAP, recommended_workers(profile, "beast")))
        return max(1, min(STAGE9_TS_PARALLEL_NORMAL_CAP, recommended_workers(profile, "normal")))
    except Exception:
        return safe_fallback


def performance_mode_options(profile: CPUProfile) -> tuple[PerformanceModeOption, ...]:
    """Build operator-facing modes without exposing topology details to the UI."""
    normal_workers = recommended_workers(profile, "normal")
    beast_workers = recommended_workers(profile, "beast")
    extreme_workers = recommended_workers(profile, "extreme")
    basis = "P-core threads" if profile.p_core_threads is not None else "available logical threads"

    options: list[PerformanceModeOption] = [
        PerformanceModeOption(
            key="normal",
            label=f"Normal ({normal_workers} workers)",
            workers=normal_workers,
            description="Balanced mode for interactive work.",
            detail=f"Uses an explicit worker cap of {normal_workers} based on {basis}, leaving headroom for the OS, Streamlit, and background tasks.",
        )
    ]
    if beast_workers > normal_workers:
        options.append(
            PerformanceModeOption(
                key="beast",
                label=f"High ({beast_workers} workers)",
                workers=beast_workers,
                description="Aggressive mode that leaves only a small safety margin.",
                detail=f"Targets {beast_workers} workers from the {basis}-aware heuristic, leaving roughly two threads free for the rest of the system.",
            )
        )
    if extreme_workers > beast_workers:
        detail = (
            f"Targets the full {basis} budget with {extreme_workers} workers."
            if profile.p_core_threads is not None
            else f"Uses the maximum dashboard-supported worker cap of {extreme_workers}."
        )
        options.append(
            PerformanceModeOption(
                key="extreme",
                label=f"Maximum ({extreme_workers} workers)",
                workers=extreme_workers,
                description="Maximum throughput mode for unattended runs.",
                detail=detail,
            )
        )
    options.append(
        PerformanceModeOption(
            key="custom",
            label="Custom",
            workers=None,
            description="Manual worker cap.",
            detail="Specify an explicit worker count if you want to override the scheduler directly.",
        )
    )
    return tuple(options)
