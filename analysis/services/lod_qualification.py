"""One-shot held-out qualification for an adaptively selected LoD candidate.

Adaptive search data are used only to nominate a candidate and its immediately
lower tested neighbor.  This module evaluates that fixed pair once on disjoint
held-out seed records.  A failed candidate is returned as failed.  The helper
does not search the holdout records for a replacement candidate.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from collections.abc import Mapping
from typing import Any, Sequence

import numpy as np
from numpy.typing import ArrayLike

from analysis.services.uncertainty import (
    stratified_moving_block_bootstrap,
    wilson_interval,
)


@dataclass(frozen=True)
class AdaptiveLodCandidate:
    """A candidate and lower neighbor fixed by an adaptive search."""

    candidate_nm: int
    lower_neighbor_nm: int
    search_seed_ids: tuple[int, ...]


@dataclass(frozen=True)
class HeldoutSymbolSequence:
    """One independent held-out transmitted and decoded symbol record."""

    seed_id: int
    symbols_tx: ArrayLike
    symbols_rx: ArrayLike


@dataclass(frozen=True)
class LodQualificationSettings:
    """Validated settings for one-shot Stage-2 LoD qualification."""

    enabled: bool
    base_seed: int
    holdout_seed_count: int
    holdout_seed_ids: tuple[int, ...] | None
    sequence_length: int
    block_length_symbols: int
    bootstrap_replicates: int
    bootstrap_random_seed: int
    confidence_level: float
    calibration_seed_count: int

    def to_fingerprint(self) -> dict[str, Any]:
        """Return the settings that determine reusable Stage-2 evidence."""

        return {
            "enabled": self.enabled,
            "base_seed": self.base_seed,
            "holdout_seed_count": self.holdout_seed_count,
            "holdout_seed_ids": self.holdout_seed_ids,
            "sequence_length": self.sequence_length,
            "block_length_symbols": self.block_length_symbols,
            "bootstrap_replicates": self.bootstrap_replicates,
            "bootstrap_random_seed": self.bootstrap_random_seed,
            "confidence_level": self.confidence_level,
            "calibration_seed_count": self.calibration_seed_count,
        }


def resolve_lod_qualification_settings(
    config: Mapping[str, Any],
    *,
    args: Any | None = None,
) -> LodQualificationSettings:
    """Resolve optional rigorous LoD settings without changing legacy defaults.

    The public configuration location is ``analysis.lod_qualification``.  The
    mapping is intentionally optional and defaults to disabled, so existing
    numbered-stage commands retain their previous behavior.  A future CLI can
    override ``enabled`` through ``args.lod_heldout_qualification`` without a
    service API change.
    """

    analysis = config.get("analysis", {})
    raw: Any = analysis.get("lod_qualification", {}) if isinstance(analysis, Mapping) else {}
    if isinstance(raw, bool):
        settings: Mapping[str, Any] = {"enabled": raw}
    elif isinstance(raw, Mapping):
        settings = raw
    else:
        raise TypeError("analysis.lod_qualification must be a mapping or boolean")

    cli_enabled = getattr(args, "lod_heldout_qualification", None) if args is not None else None
    enabled = bool(settings.get("enabled", False)) if cli_enabled is None else bool(cli_enabled)
    pipeline = config.get("pipeline", {})
    if not isinstance(pipeline, Mapping):
        pipeline = {}
    base_seed = _nonnegative_integer(
        settings.get("base_seed", pipeline.get("random_seed", 2025)),
        name="analysis.lod_qualification.base_seed",
    )
    holdout_count = _positive_integer(
        settings.get("holdout_seed_count", 8),
        name="analysis.lod_qualification.holdout_seed_count",
    )
    sequence_length = _positive_integer(
        settings.get(
            "sequence_length",
            config.get("_lod_validate_seq_len", pipeline.get("sequence_length", 1000)),
        ),
        name="analysis.lod_qualification.sequence_length",
    )
    block_length = _positive_integer(
        settings.get("block_length_symbols", 8),
        name="analysis.lod_qualification.block_length_symbols",
    )
    if block_length > sequence_length:
        raise ValueError(
            "analysis.lod_qualification.block_length_symbols must not exceed sequence_length"
        )
    bootstrap_replicates = _positive_integer(
        settings.get("bootstrap_replicates", 2000),
        name="analysis.lod_qualification.bootstrap_replicates",
    )
    if bootstrap_replicates < 2:
        raise ValueError("analysis.lod_qualification.bootstrap_replicates must be at least two")
    bootstrap_seed = _nonnegative_integer(
        settings.get("bootstrap_random_seed", (base_seed + 0x42535450) % (2**31 - 1)),
        name="analysis.lod_qualification.bootstrap_random_seed",
    )
    confidence_level = float(settings.get("confidence_level", 0.95))
    if not math.isfinite(confidence_level) or not 0.0 < confidence_level < 1.0:
        raise ValueError(
            "analysis.lod_qualification.confidence_level must be strictly between zero and one"
        )
    calibration_count = _positive_integer(
        settings.get("calibration_seed_count", 10),
        name="analysis.lod_qualification.calibration_seed_count",
    )

    explicit_raw = settings.get("holdout_seed_ids")
    explicit: tuple[int, ...] | None
    if explicit_raw is None:
        explicit = None
    elif isinstance(explicit_raw, Sequence) and not isinstance(explicit_raw, (str, bytes)):
        explicit = _validated_seed_ids(explicit_raw, name="analysis.lod_qualification.holdout_seed_ids")
        holdout_count = len(explicit)
    else:
        raise TypeError("analysis.lod_qualification.holdout_seed_ids must be a sequence")

    return LodQualificationSettings(
        enabled=enabled,
        base_seed=base_seed,
        holdout_seed_count=holdout_count,
        holdout_seed_ids=explicit,
        sequence_length=sequence_length,
        block_length_symbols=block_length,
        bootstrap_replicates=bootstrap_replicates,
        bootstrap_random_seed=bootstrap_seed,
        confidence_level=confidence_level,
        calibration_seed_count=calibration_count,
    )


@dataclass(frozen=True)
class HeldoutLodQualification:
    """Tidy result of a fixed-candidate held-out LoD qualification."""

    candidate_nm: int
    lower_neighbor_nm: int
    target_ser: float
    search_seed_ids: tuple[int, ...]
    holdout_seed_ids: tuple[int, ...]
    block_length_symbols: int
    bootstrap_replicates: int
    bootstrap_random_seed: int
    confidence_level: float
    candidate_symbols: int
    candidate_errors: int
    candidate_ser: float
    candidate_bootstrap_lower: float
    candidate_bootstrap_median: float
    candidate_bootstrap_upper: float
    candidate_wilson_upper: float
    candidate_qualification_upper: float
    lower_neighbor_symbols: int
    lower_neighbor_errors: int
    lower_neighbor_ser: float
    lower_neighbor_bootstrap_lower: float
    lower_neighbor_bootstrap_median: float
    lower_neighbor_bootstrap_upper: float
    lower_neighbor_wilson_upper: float
    lower_neighbor_qualification_upper: float
    candidate_qualifies: bool
    lower_neighbor_qualifies: bool
    qualified: bool
    failure_reason: str | None

    def to_record(self) -> dict[str, Any]:
        """Return one flat record suitable for CSV or tabular reporting."""

        return {
            "candidate_nm": self.candidate_nm,
            "lower_neighbor_nm": self.lower_neighbor_nm,
            "target_ser": self.target_ser,
            "search_seed_ids": ";".join(str(seed) for seed in self.search_seed_ids),
            "holdout_seed_ids": ";".join(str(seed) for seed in self.holdout_seed_ids),
            "block_length_symbols": self.block_length_symbols,
            "bootstrap_replicates": self.bootstrap_replicates,
            "bootstrap_random_seed": self.bootstrap_random_seed,
            "confidence_level": self.confidence_level,
            "candidate_symbols": self.candidate_symbols,
            "candidate_errors": self.candidate_errors,
            "candidate_ser": self.candidate_ser,
            "candidate_bootstrap_lower": self.candidate_bootstrap_lower,
            "candidate_bootstrap_median": self.candidate_bootstrap_median,
            "candidate_bootstrap_upper": self.candidate_bootstrap_upper,
            "candidate_wilson_upper": self.candidate_wilson_upper,
            "candidate_qualification_upper": self.candidate_qualification_upper,
            "lower_neighbor_symbols": self.lower_neighbor_symbols,
            "lower_neighbor_errors": self.lower_neighbor_errors,
            "lower_neighbor_ser": self.lower_neighbor_ser,
            "lower_neighbor_bootstrap_lower": self.lower_neighbor_bootstrap_lower,
            "lower_neighbor_bootstrap_median": self.lower_neighbor_bootstrap_median,
            "lower_neighbor_bootstrap_upper": self.lower_neighbor_bootstrap_upper,
            "lower_neighbor_wilson_upper": self.lower_neighbor_wilson_upper,
            "lower_neighbor_qualification_upper": self.lower_neighbor_qualification_upper,
            "candidate_qualifies": self.candidate_qualifies,
            "lower_neighbor_qualifies": self.lower_neighbor_qualifies,
            "qualified": self.qualified,
            "failure_reason": self.failure_reason or "",
            "qualification_rule": (
                "fixed candidate qualifies when max(block-bootstrap upper, Wilson upper) "
                "is at most target and the fixed lower neighbor does not qualify"
            ),
            "holdout_reuse_policy": (
                "one fixed candidate and lower neighbor only, do not rescan this holdout set"
            ),
        }

    def to_frame(self) -> Any:
        """Return the result as a one-row pandas DataFrame."""

        import pandas as pd

        return pd.DataFrame([self.to_record()])

    def to_stage_record(self) -> dict[str, Any]:
        """Return the stable audit fields used by numbered LoD stages."""

        record = lod_qualification_audit_defaults(enabled=True)
        record.update(
            {
                "lod_qualification_candidate_nm": self.candidate_nm,
                "lod_qualification_lower_neighbor_nm": self.lower_neighbor_nm,
                "lod_qualification_search_seed_ids": ";".join(
                    str(seed) for seed in self.search_seed_ids
                ),
                "lod_qualification_holdout_seed_ids": ";".join(
                    str(seed) for seed in self.holdout_seed_ids
                ),
                "lod_qualification_holdout_seed_count": len(self.holdout_seed_ids),
                "lod_qualification_block_length_symbols": self.block_length_symbols,
                "lod_qualification_bootstrap_replicates": self.bootstrap_replicates,
                "lod_qualification_bootstrap_random_seed": self.bootstrap_random_seed,
                "lod_qualification_confidence_level": self.confidence_level,
                "lod_qualification_candidate_symbols": self.candidate_symbols,
                "lod_qualification_candidate_errors": self.candidate_errors,
                "lod_qualification_candidate_ser": self.candidate_ser,
                "lod_qualification_candidate_bootstrap_upper": self.candidate_bootstrap_upper,
                "lod_qualification_candidate_wilson_upper": self.candidate_wilson_upper,
                "lod_qualification_candidate_upper": self.candidate_qualification_upper,
                "lod_qualification_lower_symbols": self.lower_neighbor_symbols,
                "lod_qualification_lower_errors": self.lower_neighbor_errors,
                "lod_qualification_lower_ser": self.lower_neighbor_ser,
                "lod_qualification_lower_bootstrap_upper": self.lower_neighbor_bootstrap_upper,
                "lod_qualification_lower_wilson_upper": self.lower_neighbor_wilson_upper,
                "lod_qualification_lower_upper": self.lower_neighbor_qualification_upper,
                "lod_qualification_candidate_qualifies": self.candidate_qualifies,
                "lod_qualification_lower_qualifies": self.lower_neighbor_qualifies,
                "lod_qualification_qualified": self.qualified,
                "lod_qualification_failure_reason": self.failure_reason or "",
            }
        )
        return record


def lod_qualification_audit_defaults(*, enabled: bool = False) -> dict[str, Any]:
    """Return a stable Stage-2 audit schema for every execution outcome."""

    return {
        "lod_qualification_enabled": bool(enabled),
        "lod_qualification_method": (
            "fixed_candidate_disjoint_holdout" if enabled else "legacy_full_seed_validation"
        ),
        "lod_qualification_candidate_nm": float("nan"),
        "lod_qualification_lower_neighbor_nm": float("nan"),
        "lod_qualification_search_seed_ids": "",
        "lod_qualification_holdout_seed_ids": "",
        "lod_qualification_holdout_seed_count": 0,
        "lod_qualification_block_length_symbols": 0,
        "lod_qualification_bootstrap_replicates": 0,
        "lod_qualification_bootstrap_random_seed": -1,
        "lod_qualification_confidence_level": float("nan"),
        "lod_qualification_candidate_symbols": 0,
        "lod_qualification_candidate_errors": 0,
        "lod_qualification_candidate_ser": float("nan"),
        "lod_qualification_candidate_bootstrap_upper": float("nan"),
        "lod_qualification_candidate_wilson_upper": float("nan"),
        "lod_qualification_candidate_upper": float("nan"),
        "lod_qualification_lower_symbols": 0,
        "lod_qualification_lower_errors": 0,
        "lod_qualification_lower_ser": float("nan"),
        "lod_qualification_lower_bootstrap_upper": float("nan"),
        "lod_qualification_lower_wilson_upper": float("nan"),
        "lod_qualification_lower_upper": float("nan"),
        "lod_qualification_candidate_qualifies": False,
        "lod_qualification_lower_qualifies": False,
        "lod_qualification_qualified": False,
        "lod_qualification_failure_reason": "",
        "lod_qualification_holdout_reuse_policy": (
            "one fixed candidate and lower neighbor only, do not rescan this holdout set"
            if enabled
            else ""
        ),
    }


def select_adaptive_lod_candidate(
    *,
    candidate_nm: int,
    tested_nm: Sequence[int],
    search_seed_ids: Sequence[int],
) -> AdaptiveLodCandidate:
    """Fix a search candidate and its immediate lower tested neighbor.

    The selection is completed before any holdout record is inspected.  A
    missing lower tested point is an incomplete adaptive search rather than a
    reason to invent or search for a replacement on holdout data.
    """

    candidate = _positive_integer(candidate_nm, name="candidate_nm")
    search_seeds = _validated_seed_ids(search_seed_ids, name="search_seed_ids")
    tested: set[int] = set()
    for index, value in enumerate(tested_nm):
        tested.add(_positive_integer(value, name=f"tested_nm[{index}]"))
    lower_points = [value for value in tested if value < candidate]
    if not lower_points:
        raise ValueError("adaptive search did not test a point below candidate_nm")
    return AdaptiveLodCandidate(
        candidate_nm=candidate,
        lower_neighbor_nm=max(lower_points),
        search_seed_ids=search_seeds,
    )


def derive_disjoint_holdout_seeds(
    *,
    base_seed: int,
    search_seed_ids: Sequence[int],
    count: int,
) -> tuple[int, ...]:
    """Derive deterministic unique 31-bit holdout seeds disjoint from search."""

    base = _nonnegative_integer(base_seed, name="base_seed")
    requested = _positive_integer(count, name="count")
    search = _validated_seed_ids(search_seed_ids, name="search_seed_ids")
    excluded = set(search)
    seed_sequence = np.random.SeedSequence([base, 0x484F4C44])
    rng = np.random.default_rng(seed_sequence)
    output: list[int] = []
    while len(output) < requested:
        candidate = int(rng.integers(0, 2**31 - 1))
        if candidate in excluded:
            continue
        excluded.add(candidate)
        output.append(candidate)
    return tuple(output)


def qualify_heldout_lod(
    adaptive_candidate: AdaptiveLodCandidate,
    candidate_records: Sequence[HeldoutSymbolSequence],
    lower_neighbor_records: Sequence[HeldoutSymbolSequence],
    *,
    target_ser: float,
    block_length: int,
    bootstrap_replicates: int,
    bootstrap_random_seed: int,
    alphabet_size: int | None = None,
    confidence_level: float = 0.95,
) -> HeldoutLodQualification:
    """Qualify one adaptively nominated LoD candidate on held-out records.

    The upper bound used for qualification is the larger of the central
    moving-block-bootstrap upper percentile and the Wilson upper bound.  The
    Wilson term prevents a degenerate zero-width bound when no held-out errors
    are observed.  For dependent records, the block-bootstrap term normally
    controls the qualification bound.
    """

    candidate_nm = _positive_integer(adaptive_candidate.candidate_nm, name="candidate_nm")
    lower_nm = _positive_integer(
        adaptive_candidate.lower_neighbor_nm,
        name="lower_neighbor_nm",
    )
    if lower_nm >= candidate_nm:
        raise ValueError("lower_neighbor_nm must be strictly smaller than candidate_nm")
    search_seeds = _validated_seed_ids(
        adaptive_candidate.search_seed_ids,
        name="search_seed_ids",
    )
    target = float(target_ser)
    if not math.isfinite(target) or not 0.0 < target < 1.0:
        raise ValueError("target_ser must be finite and strictly between zero and one")
    level = float(confidence_level)
    if not math.isfinite(level) or not 0.0 < level < 1.0:
        raise ValueError("confidence_level must be finite and strictly between zero and one")
    block = _positive_integer(block_length, name="block_length")
    repetitions = _positive_integer(bootstrap_replicates, name="bootstrap_replicates")
    if repetitions < 2:
        raise ValueError("bootstrap_replicates must be at least two")
    bootstrap_seed = _nonnegative_integer(
        bootstrap_random_seed,
        name="bootstrap_random_seed",
    )

    candidate_by_seed = _records_by_seed(candidate_records, label="candidate_records")
    lower_by_seed = _records_by_seed(
        lower_neighbor_records,
        label="lower_neighbor_records",
    )
    if set(candidate_by_seed) != set(lower_by_seed):
        raise ValueError("candidate and lower-neighbor holdout seed IDs must match exactly")
    holdout_seeds = tuple(sorted(candidate_by_seed))
    overlap = sorted(set(search_seeds).intersection(holdout_seeds))
    if overlap:
        overlap_text = ", ".join(str(seed) for seed in overlap)
        raise ValueError(f"adaptive-search and held-out seed IDs overlap: {overlap_text}")

    candidate_tx: list[ArrayLike] = []
    candidate_rx: list[ArrayLike] = []
    lower_tx: list[ArrayLike] = []
    lower_rx: list[ArrayLike] = []
    for seed in holdout_seeds:
        candidate_record = candidate_by_seed[seed]
        lower_record = lower_by_seed[seed]
        candidate_tx_array = np.asarray(candidate_record.symbols_tx)
        candidate_rx_array = np.asarray(candidate_record.symbols_rx)
        lower_tx_array = np.asarray(lower_record.symbols_tx)
        lower_rx_array = np.asarray(lower_record.symbols_rx)
        if candidate_tx_array.shape != lower_tx_array.shape:
            raise ValueError(f"candidate and lower-neighbor TX lengths differ for seed {seed}")
        if not np.array_equal(candidate_tx_array, lower_tx_array):
            raise ValueError(f"candidate and lower-neighbor TX symbols differ for seed {seed}")
        if candidate_rx_array.shape != lower_rx_array.shape:
            raise ValueError(f"candidate and lower-neighbor RX lengths differ for seed {seed}")
        candidate_tx.append(candidate_record.symbols_tx)
        candidate_rx.append(candidate_record.symbols_rx)
        lower_tx.append(lower_record.symbols_tx)
        lower_rx.append(lower_record.symbols_rx)

    alphabet = _resolve_alphabet_size(
        [*candidate_tx, *candidate_rx, *lower_tx, *lower_rx],
        alphabet_size=alphabet_size,
    )
    candidate_metrics = stratified_moving_block_bootstrap(
        candidate_tx,
        candidate_rx,
        block_length=block,
        replicates=repetitions,
        alphabet_size=alphabet,
        random_seed=bootstrap_seed,
        confidence_level=level,
    )
    lower_metrics = stratified_moving_block_bootstrap(
        lower_tx,
        lower_rx,
        block_length=block,
        replicates=repetitions,
        alphabet_size=alphabet,
        random_seed=bootstrap_seed,
        confidence_level=level,
    )

    candidate_symbols, candidate_errors = _error_counts(candidate_tx, candidate_rx)
    lower_symbols, lower_errors = _error_counts(lower_tx, lower_rx)
    candidate_wilson = wilson_interval(
        candidate_errors,
        candidate_symbols,
        confidence_level=level,
    )
    lower_wilson = wilson_interval(
        lower_errors,
        lower_symbols,
        confidence_level=level,
    )
    candidate_upper = max(candidate_metrics.ser_interval.upper, candidate_wilson.upper)
    lower_upper = max(lower_metrics.ser_interval.upper, lower_wilson.upper)
    candidate_passes = bool(candidate_upper <= target)
    lower_passes = bool(lower_upper <= target)
    qualified = candidate_passes and not lower_passes
    if not candidate_passes:
        failure_reason = "candidate_upper_bound_exceeds_target"
    elif lower_passes:
        failure_reason = "lower_neighbor_also_qualifies"
    else:
        failure_reason = None

    return HeldoutLodQualification(
        candidate_nm=candidate_nm,
        lower_neighbor_nm=lower_nm,
        target_ser=target,
        search_seed_ids=search_seeds,
        holdout_seed_ids=holdout_seeds,
        block_length_symbols=block,
        bootstrap_replicates=repetitions,
        bootstrap_random_seed=bootstrap_seed,
        confidence_level=level,
        candidate_symbols=candidate_symbols,
        candidate_errors=candidate_errors,
        candidate_ser=candidate_metrics.ser,
        candidate_bootstrap_lower=candidate_metrics.ser_interval.lower,
        candidate_bootstrap_median=candidate_metrics.ser_interval.median,
        candidate_bootstrap_upper=candidate_metrics.ser_interval.upper,
        candidate_wilson_upper=candidate_wilson.upper,
        candidate_qualification_upper=candidate_upper,
        lower_neighbor_symbols=lower_symbols,
        lower_neighbor_errors=lower_errors,
        lower_neighbor_ser=lower_metrics.ser,
        lower_neighbor_bootstrap_lower=lower_metrics.ser_interval.lower,
        lower_neighbor_bootstrap_median=lower_metrics.ser_interval.median,
        lower_neighbor_bootstrap_upper=lower_metrics.ser_interval.upper,
        lower_neighbor_wilson_upper=lower_wilson.upper,
        lower_neighbor_qualification_upper=lower_upper,
        candidate_qualifies=candidate_passes,
        lower_neighbor_qualifies=lower_passes,
        qualified=qualified,
        failure_reason=failure_reason,
    )


def _records_by_seed(
    records: Sequence[HeldoutSymbolSequence],
    *,
    label: str,
) -> dict[int, HeldoutSymbolSequence]:
    try:
        record_count = len(records)
    except TypeError as exc:
        raise TypeError(f"{label} must be a sequence of HeldoutSymbolSequence records") from exc
    if record_count == 0:
        raise ValueError(f"{label} must contain at least one held-out seed record")
    output: dict[int, HeldoutSymbolSequence] = {}
    for index, record in enumerate(records):
        if not isinstance(record, HeldoutSymbolSequence):
            raise TypeError(f"{label}[{index}] must be a HeldoutSymbolSequence")
        seed = _nonnegative_integer(record.seed_id, name=f"{label}[{index}].seed_id")
        if seed in output:
            raise ValueError(f"{label} contains duplicate seed ID {seed}")
        output[seed] = record
    return output


def _validated_seed_ids(seed_ids: Sequence[int], *, name: str) -> tuple[int, ...]:
    try:
        count = len(seed_ids)
    except TypeError as exc:
        raise TypeError(f"{name} must be a sequence of integers") from exc
    if count == 0:
        raise ValueError(f"{name} must contain at least one seed ID")
    output = tuple(
        _nonnegative_integer(seed, name=f"{name}[{index}]")
        for index, seed in enumerate(seed_ids)
    )
    if len(set(output)) != len(output):
        raise ValueError(f"{name} must not contain duplicate seed IDs")
    return tuple(sorted(output))


def _resolve_alphabet_size(
    sequences: Sequence[ArrayLike],
    *,
    alphabet_size: int | None,
) -> int:
    if alphabet_size is not None:
        alphabet = _positive_integer(alphabet_size, name="alphabet_size")
        if alphabet < 2:
            raise ValueError("alphabet_size must be at least two")
        return alphabet
    maximum = 0
    for index, sequence in enumerate(sequences):
        array = np.asarray(sequence)
        if array.ndim != 1 or array.size == 0:
            raise ValueError(f"symbol sequence {index} must be nonempty and one-dimensional")
        if not np.issubdtype(array.dtype, np.number):
            raise TypeError(f"symbol sequence {index} must contain numeric symbols")
        numeric = array.astype(float)
        if not np.all(np.isfinite(numeric)) or not np.all(numeric == np.floor(numeric)):
            raise ValueError(f"symbol sequence {index} must contain finite integer symbols")
        if np.any(numeric < 0.0):
            raise ValueError(f"symbol sequence {index} must contain nonnegative symbols")
        maximum = max(maximum, int(np.max(numeric)))
    return max(2, maximum + 1)


def _error_counts(
    tx_by_seed: Sequence[ArrayLike],
    rx_by_seed: Sequence[ArrayLike],
) -> tuple[int, int]:
    symbols = 0
    errors = 0
    for tx_values, rx_values in zip(tx_by_seed, rx_by_seed, strict=True):
        tx = np.asarray(tx_values)
        rx = np.asarray(rx_values)
        symbols += int(tx.size)
        errors += int(np.count_nonzero(tx != rx))
    return symbols, errors


def _positive_integer(value: int, *, name: str) -> int:
    integer = _nonnegative_integer(value, name=name)
    if integer <= 0:
        raise ValueError(f"{name} must be positive")
    return integer


def _nonnegative_integer(value: int, *, name: str) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"{name} must be an integer")
    integer = int(value)
    if integer < 0:
        raise ValueError(f"{name} must be nonnegative")
    return integer


__all__ = [
    "AdaptiveLodCandidate",
    "HeldoutLodQualification",
    "HeldoutSymbolSequence",
    "LodQualificationSettings",
    "derive_disjoint_holdout_seeds",
    "lod_qualification_audit_defaults",
    "qualify_heldout_lod",
    "resolve_lod_qualification_settings",
    "select_adaptive_lod_candidate",
]
