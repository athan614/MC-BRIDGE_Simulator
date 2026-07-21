"""Tests for one-shot held-out LoD qualification."""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import pytest

from analysis.services.lod_qualification import (
    AdaptiveLodCandidate,
    HeldoutSymbolSequence,
    derive_disjoint_holdout_seeds,
    qualify_heldout_lod,
)


def _records(
    seed_ids: Iterable[int],
    *,
    length: int,
    error_slice: slice | None,
) -> list[HeldoutSymbolSequence]:
    records: list[HeldoutSymbolSequence] = []
    for offset, seed_id in enumerate(seed_ids):
        tx = np.tile([0, 1], length // 2)
        if tx.size < length:
            tx = np.append(tx, offset % 2)
        rx = tx.copy()
        if error_slice is not None:
            indices = np.arange(length)[error_slice]
            rx[indices] = 1 - rx[indices]
        records.append(HeldoutSymbolSequence(seed_id=seed_id, symbols_tx=tx, symbols_rx=rx))
    return records


def _candidate() -> AdaptiveLodCandidate:
    return AdaptiveLodCandidate(
        candidate_nm=6400,
        lower_neighbor_nm=6000,
        search_seed_ids=(101, 102, 103),
    )


def test_heldout_lod_qualifies_fixed_candidate_and_rejects_lower_neighbor() -> None:
    holdout = (901, 902, 903, 904)
    result = qualify_heldout_lod(
        _candidate(),
        _records(holdout, length=100, error_slice=None),
        _records(holdout, length=100, error_slice=slice(0, 20)),
        target_ser=0.05,
        block_length=5,
        bootstrap_replicates=300,
        bootstrap_random_seed=7001,
        alphabet_size=2,
    )

    assert result.qualified
    assert result.candidate_qualifies
    assert not result.lower_neighbor_qualifies
    assert result.failure_reason is None
    assert result.candidate_ser == 0.0
    assert result.candidate_qualification_upper <= 0.05
    assert result.lower_neighbor_qualification_upper > 0.05
    assert result.holdout_seed_ids == holdout
    record = result.to_record()
    assert record["failure_reason"] == ""
    assert "do not rescan" in record["holdout_reuse_policy"]
    frame = result.to_frame()
    assert frame.shape == (1, len(record))
    assert bool(frame.loc[0, "qualified"])


def test_heldout_lod_fails_when_candidate_upper_bound_exceeds_target() -> None:
    holdout = (911, 912, 913)
    result = qualify_heldout_lod(
        _candidate(),
        _records(holdout, length=120, error_slice=slice(0, 18)),
        _records(holdout, length=120, error_slice=slice(0, 36)),
        target_ser=0.05,
        block_length=6,
        bootstrap_replicates=240,
        bootstrap_random_seed=7002,
        alphabet_size=2,
    )

    assert not result.qualified
    assert not result.candidate_qualifies
    assert result.failure_reason == "candidate_upper_bound_exceeds_target"


def test_heldout_lod_rejects_candidate_when_lower_neighbor_also_qualifies() -> None:
    holdout = (921, 922, 923, 924)
    result = qualify_heldout_lod(
        _candidate(),
        _records(holdout, length=100, error_slice=None),
        _records(holdout, length=100, error_slice=None),
        target_ser=0.05,
        block_length=5,
        bootstrap_replicates=200,
        bootstrap_random_seed=7003,
        alphabet_size=2,
    )

    assert not result.qualified
    assert result.candidate_qualifies
    assert result.lower_neighbor_qualifies
    assert result.failure_reason == "lower_neighbor_also_qualifies"


def test_heldout_lod_rejects_search_and_holdout_seed_overlap() -> None:
    holdout = (103, 932, 933)
    with pytest.raises(ValueError, match="overlap: 103"):
        qualify_heldout_lod(
            _candidate(),
            _records(holdout, length=80, error_slice=None),
            _records(holdout, length=80, error_slice=slice(0, 20)),
            target_ser=0.05,
            block_length=4,
            bootstrap_replicates=100,
            bootstrap_random_seed=7004,
            alphabet_size=2,
        )


def test_heldout_lod_is_reproducible_for_fixed_records_and_bootstrap_seed() -> None:
    holdout = (941, 942, 943, 944)
    arguments = (
        _candidate(),
        _records(holdout, length=160, error_slice=slice(30, 42)),
        _records(holdout, length=160, error_slice=slice(30, 78)),
    )
    keywords = {
        "target_ser": 0.12,
        "block_length": 8,
        "bootstrap_replicates": 400,
        "bootstrap_random_seed": 7005,
        "alphabet_size": 2,
    }

    first = qualify_heldout_lod(*arguments, **keywords)
    second = qualify_heldout_lod(*arguments, **keywords)

    assert first == second
    assert first.to_record() == second.to_record()


def test_serial_error_bursts_make_block_bootstrap_control_the_upper_bound() -> None:
    holdout = (951, 952, 953, 954)
    result = qualify_heldout_lod(
        _candidate(),
        _records(holdout, length=200, error_slice=slice(60, 80)),
        _records(holdout, length=200, error_slice=slice(50, 130)),
        target_ser=0.25,
        block_length=20,
        bootstrap_replicates=1200,
        bootstrap_random_seed=7006,
        alphabet_size=2,
    )

    assert result.qualified
    assert result.candidate_ser == pytest.approx(0.10)
    assert result.candidate_bootstrap_upper > result.candidate_wilson_upper
    assert result.candidate_qualification_upper == result.candidate_bootstrap_upper


def test_disjoint_holdout_seed_derivation_is_deterministic_unique_and_disjoint() -> None:
    search = (1001, 1002, 1003)
    first = derive_disjoint_holdout_seeds(base_seed=87, search_seed_ids=search, count=12)
    second = derive_disjoint_holdout_seeds(base_seed=87, search_seed_ids=search, count=12)

    assert first == second
    assert len(first) == 12
    assert len(set(first)) == 12
    assert set(first).isdisjoint(search)


def test_heldout_lod_requires_the_same_holdout_seed_panel() -> None:
    with pytest.raises(ValueError, match="seed IDs must match exactly"):
        qualify_heldout_lod(
            _candidate(),
            _records((961, 962), length=80, error_slice=None),
            _records((961, 963), length=80, error_slice=slice(0, 20)),
            target_ser=0.05,
            block_length=4,
            bootstrap_replicates=100,
            bootstrap_random_seed=7007,
            alphabet_size=2,
        )


def test_heldout_lod_requires_matched_transmitted_records() -> None:
    candidate_records = _records((971, 972), length=80, error_slice=None)
    lower_records = _records((971, 972), length=80, error_slice=slice(0, 20))
    altered = np.asarray(lower_records[0].symbols_tx).copy()
    altered[4] = 1 - altered[4]
    lower_records[0] = HeldoutSymbolSequence(
        seed_id=lower_records[0].seed_id,
        symbols_tx=altered,
        symbols_rx=lower_records[0].symbols_rx,
    )

    with pytest.raises(ValueError, match="TX symbols differ"):
        qualify_heldout_lod(
            _candidate(),
            candidate_records,
            lower_records,
            target_ser=0.05,
            block_length=4,
            bootstrap_replicates=100,
            bootstrap_random_seed=7008,
            alphabet_size=2,
        )


@pytest.mark.parametrize(
    ("candidate", "target_ser", "message"),
    [
        (AdaptiveLodCandidate(6000, 6000, (1, 2)), 0.05, "strictly smaller"),
        (AdaptiveLodCandidate(6000, 5600, (1, 1)), 0.05, "duplicate"),
        (AdaptiveLodCandidate(6000, 5600, (1, 2)), 0.0, "strictly between"),
    ],
)
def test_heldout_lod_validates_adaptive_candidate_and_target(
    candidate: AdaptiveLodCandidate,
    target_ser: float,
    message: str,
) -> None:
    holdout = (981, 982)
    with pytest.raises(ValueError, match=message):
        qualify_heldout_lod(
            candidate,
            _records(holdout, length=80, error_slice=None),
            _records(holdout, length=80, error_slice=slice(0, 20)),
            target_ser=target_ser,
            block_length=4,
            bootstrap_replicates=100,
            bootstrap_random_seed=7009,
            alphabet_size=2,
        )
