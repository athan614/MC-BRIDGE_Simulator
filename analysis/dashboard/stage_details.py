"""Human-facing stage metadata used by dashboard navigation and discovery.

Scientific descriptions and path tokens live together so a new stage can be
described, filtered, and linked to artefacts without embedding stage knowledge in
individual views.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache
import re
from typing import Any, Optional

from analysis.stages.catalog import sort_stage_ids


@dataclass(frozen=True)
class StageDetail:
    """Operator guidance and artefact hints for one public analysis stage."""
    stage_id: int
    title: str
    scientific_goal: str
    operator_note: str
    outputs: tuple[str, ...]
    controls: tuple[str, ...]
    path_tokens: tuple[str, ...]


STAGE_DETAILS: dict[int, StageDetail] = {
    1: StageDetail(
        1,
        "SER vs Nm",
        "Map detection reliability against emitted molecule budget for MoSK, CSK, and Hybrid branches.",
        "Use this when anchoring operating points, comparing CTRL ablations, or validating detector thresholds.",
        ("ser_vs_nm_*.csv", "noise-only caches", "SER refine rows"),
        ("Nm grid", "mode", "CTRL state", "detector mode", "calibration"),
        ("ser_vs_nm", "noise_only", "noise-only", "nm_refine", "ser_refine"),
    ),
    2: StageDetail(
        2,
        "LoD vs Distance",
        "Search the minimum Nm that satisfies the target SER across diffusion distances.",
        "This is the operating-envelope stage; it drives downstream anchors and distance-aware comparisons.",
        ("lod_vs_distance_*.csv", "SER/SNR distance curves"),
        ("distance grid", "target CI", "LoD seed schedule", "LoD sequence lengths", "Ts limits"),
        ("lod_vs_distance", "snr_vs_distance"),
    ),
    12: StageDetail(
        12,
        "Hybrid HDS Grid",
        "Map the Hybrid decision surface over Nm and distance after the LoD envelope is known.",
        "Use this after Stage 2A when you want the Hybrid-only decomposition surface, not when you just need LoD-vs-distance first.",
        ("hybrid_hds_grid.csv",),
        ("LoD anchors", "distance grid", "Nm candidate ladder", "CTRL state", "resume"),
        ("hybrid_hds_grid", "hds_grid", "hybrid_hds"),
    ),
    3: StageDetail(
        3,
        "Device FoM",
        "Probe gm/C and device noise trade-offs to quantify receiver-side design leverage.",
        "Use after LoD anchoring when you want to expose OECT design sensitivity without disturbing transport physics.",
        ("device_fom_*.csv", "device FoM plots"),
        ("gm grid", "Ctot grid", "anchor distance", "anchor Nm"),
        ("device_fom", "fig_device_fom"),
    ),
    4: StageDetail(
        4,
        "Guard Frontier (Experimental)",
        "Measure the Ts/ISI trade-space and guard-factor frontiers around the chosen operating point.",
        "Experimental stage. It makes throughput, ISI robustness, and guard penalties explicit, but some operating points can take extremely long to finish.",
        ("guard_frontier_*.csv", "guard_tradeoff_*.csv", "isi_grid_hybrid.csv"),
        ("guard factor", "ISI memory", "Ts cap", "sampling cap"),
        ("guard_frontier", "guard_tradeoff", "isi_grid", "isi_tradeoff"),
    ),
    8: StageDetail(
        8,
        "Sensitivity",
        "Run controlled perturbations over transport, binding, device, and correlation parameters.",
        "Use this to quantify robustness margins around the baseline calibration.",
        ("sensitivity_*.csv", "fig_sensitivity_*.png"),
        ("target metric", "freeze calibration", "point workers", "ISI on/off"),
        ("sensitivity_", "fig_sensitivity"),
    ),
    9: StageDetail(
        9,
        "Ts Sweep",
        "Sweep symbol period multipliers to expose SNR and SER sensitivity to timing choices.",
        "Use when tuning throughput against ISI and decision-window behavior. Shorter Ts raises nominal symbol rate but usually increases ISI; longer Ts suppresses ISI and often improves SER/SNR at the cost of raw bits/s, so the best operating point can sit at an intermediate Ts.",
        ("snr_vs_ts_*.csv", "fig_snr_vs_ts*.png", "snr_panels_summary*.csv"),
        ("Ts grid", "anchor Nm policy", "distance", "sequence length", "ISI on/off"),
        ("snr_vs_ts", "fig_snr_vs_ts", "snr_panels", "stage09_parts"),
    ),
    10: StageDetail(
        10,
        "Information-retention proxy",
        "Estimate memoryless scalar decision-statistic soft-MI proxy metrics from calibration statistics and confusion structure.",
        "Use as a receiver-design screening proxy; it is not a finite-memory sequence information-rate estimator under ISI.",
        ("capacity_bounds*.csv", "capacity_bounds_table.tex", "fig_capacity_*.png"),
        ("target SER", "MC samples", "ablation mode"),
        ("capacity_bounds", "fig_capacity"),
    ),
    11: StageDetail(
        11,
        "Hybrid Benchmarks (Experimental)",
        "Assemble HDS, QNSI, and IRT views for multidimensional Hybrid-mode interpretation.",
        "Experimental stage. It is the integrative visualization layer for Hybrid behavior, and some benchmark combinations can still be heavy or brittle while the workflow matures.",
        ("hybrid benchmark figures", "HDS/QNSI/IRT outputs"),
        ("realistic ONSI", "HDS CSK contour mode"),
        ("hybrid_multidim", "hybrid_multidim_benchmarks", "fig_hybrid_multidim_benchmarks", "qnsi"),
    ),
}


def stage_detail(stage_id: int) -> Optional[StageDetail]:
    """Return operator metadata for a registered stage."""
    return STAGE_DETAILS.get(int(stage_id))


_MATCH_WORD_RE = re.compile(r"[a-z0-9]+")
_STAGE_ID_TOKEN_RE = re.compile(r"(?<![A-Za-z0-9])\d+(?![A-Za-z0-9])")


def _normalized_text_words(text: str) -> tuple[str, ...]:
    return tuple(_MATCH_WORD_RE.findall(str(text).lower()))


@lru_cache(maxsize=None)
def _normalized_pattern_words(pattern: str) -> tuple[str, ...]:
    return _normalized_text_words(pattern)


def matches_stage_pattern(text: str, pattern: str) -> bool:
    """Match stage path tokens on normalized word boundaries."""
    text_words = _normalized_text_words(text)
    pattern_words = _normalized_pattern_words(pattern)
    if not text_words or not pattern_words:
        return False
    span = len(pattern_words)
    if span == 1:
        return pattern_words[0] in text_words
    for index in range(len(text_words) - span + 1):
        if text_words[index : index + span] == pattern_words:
            return True
    return False


def stage_ids_from_metadata(*candidates: Any) -> tuple[int, ...]:
    """Extract canonical stage identifiers from nested metadata candidates."""
    resolved: list[int] = []

    def _collect(value: Any) -> None:
        if value is None or isinstance(value, bool):
            return
        if isinstance(value, int):
            resolved.append(int(value))
            return
        if isinstance(value, float):
            if value.is_integer():
                resolved.append(int(value))
            return
        if isinstance(value, str):
            resolved.extend(int(token) for token in _STAGE_ID_TOKEN_RE.findall(value))
            return
        if isinstance(value, dict):
            _collect(value.get("stage_ids"))
            _collect(value.get("stage_id"))
            return
        if isinstance(value, Sequence):
            for item in value:
                _collect(item)

    for candidate in candidates:
        _collect(candidate)
    return sort_stage_ids(resolved)


def infer_stage_id(path_text: str) -> Optional[int]:
    """Infer a single stage only when path evidence is unambiguous."""
    candidate = str(path_text)
    matched: list[tuple[int, int, int]] = []
    for stage_id, detail in STAGE_DETAILS.items():
        for token in detail.path_tokens:
            if matches_stage_pattern(candidate, token):
                matched.append((len(_normalized_pattern_words(token)), len(token), stage_id))
    if not matched:
        return None
    matched.sort(reverse=True)
    return matched[0][2]


RELEASE_RECIPES: tuple[dict[str, object], ...] = (
    {
        "key": "core",
        "label": "Quick core check",
        "summary": "01, 02A, 03, and 04 with faster validation settings",
        "details": "Runs MoSK, CSK, and Hybrid. Add 02B when you want the Hybrid HDS surface as well.",
        "stage_ids": (1, 2, 3, 4),
        "modes": ("MoSK", "CSK", "Hybrid"),
        "preset": "verify",
        "ablation": "both",
    },
    {
        "key": "sensitivity",
        "label": "Sensitivity + timing check",
        "summary": "Stages 8-9 for robustness and Ts/ISI trade-offs",
        "details": "Runs Hybrid only with faster validation settings.",
        "stage_ids": (8, 9),
        "modes": ("Hybrid",),
        "preset": "verify",
        "ablation": "both",
    },
    {
        "key": "timing",
        "label": "Timing scan",
        "summary": "Stage 9 timing sweeps",
        "details": "Runs CSK and Hybrid with faster validation settings.",
        "stage_ids": (9,),
        "modes": ("CSK", "Hybrid"),
        "preset": "verify",
        "ablation": "both",
    },
    {
        "key": "capacity",
        "label": "Information retention + Hybrid summary",
        "summary": "Stages 10-11 for information-retention and Hybrid diagnostics",
        "details": "Runs MoSK, CSK, and Hybrid.",
        "stage_ids": (10, 11),
        "modes": ("MoSK", "CSK", "Hybrid"),
        "preset": "ieee",
        "ablation": "both",
    },
)
