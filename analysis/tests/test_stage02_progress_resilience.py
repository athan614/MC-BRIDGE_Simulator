"""Tests for Stage 02 progress recovery and partial-result resilience."""

from pathlib import Path

import pandas as pd
import pytest

from analysis.stages.stage02_lod_vs_distance import (
    _drop_lod_resume_retry_distances,
    _lod_csv_row_matches_resume_hash,
    _lod_failure_result,
    _lod_result_columns,
    _lod_resume_canonical_purge_distances,
    _lod_resume_seed_progress,
    _lod_state_matches_resume_hash,
)
from analysis.services import stage_results


STAGE02_PATH = Path("analysis/stages/stage02_lod_vs_distance.py")


def test_stage02_worker_label_uses_execute_scope_ctrl_flag() -> None:
    source = STAGE02_PATH.read_text(encoding="utf-8")

    assert "Stage 02 LoD | {mode} | {'CTRL on' if use_ctrl else 'CTRL off'} | d={dist} um" in source
    assert "Stage 02 LoD | {mode} | {'CTRL on' if use_ctrl_flag else 'CTRL off'} | d={dist} um" not in source


def test_stage02_drain_thread_handles_broken_queue_shutdown() -> None:
    source = STAGE02_PATH.read_text(encoding="utf-8")

    assert "except (BrokenPipeError, EOFError, OSError):" in source


def test_stage02_timeout_path_restarts_pool_when_cancel_fails() -> None:
    source = STAGE02_PATH.read_text(encoding="utf-8")

    assert "cancelled = done_future.cancel()" in source
    assert "backend.global_pool.force_kill()" in source
    assert "d_run_work_with_queues[next_idx:next_idx] = requeue_distances" in source


def test_stage02_lod_distance_warmup_defaults_to_parallel_launch() -> None:
    source = STAGE02_PATH.read_text(encoding="utf-8")

    assert 'getattr(args, "lod_distance_warmup_count", 0)' in source
    assert "def _active_batch_limit() -> int:" in source
    assert "return batch_size" in source


def test_stage02_closes_lod_parent_progress_task() -> None:
    source = STAGE02_PATH.read_text(encoding="utf-8")

    assert "close_progress(lod_bar)" in source


def test_lod_failure_result_keeps_stage02_audit_schema() -> None:
    row = _lod_failure_result(
        65,
        mode="MoSK",
        use_ctrl=False,
        corr_mode="measured",
        estimated_progress=29,
        cfg={
            "pipeline": {
                "lod_nm_max": 300,
                "symbol_period_s": 1.25,
                "enable_isi": True,
                "isi_memory_symbols": 2,
            },
            "detection": {"decision_window_s": 1.0},
        },
        skipped_reason="timeout",
        timeout_cancelled=False,
    )

    assert row["distance_um"] == 65
    assert row["mode"] == "MoSK"
    assert row["use_ctrl"] is False
    assert row["correlation_mode"] == "measured"
    assert row["lod_found"] is False
    assert row["skipped_reason"] == "timeout"
    assert row["timeout_cancelled"] is False
    assert row["lod_nm_ceiling"] == 300
    assert "data_rate_bps" in row
    assert "lod_time_total_s" in row
    assert "rho_signal_ctrl_used" in row
    assert "rho_between_channels_after_ctrl_used" in row
    assert "rho_signal_ctrl_measured" in row
    assert "rho_cc_measured" in row
    assert row["rho_signal_ctrl_source"] == ""
    assert row["rho_between_channels_after_ctrl_source"] == ""
    assert row["rho_signal_ctrl_fallback_applied"] is False
    assert row["rho_between_channels_after_ctrl_fallback_applied"] is False


@pytest.mark.parametrize("failure_first", [False, True])
def test_stage02_staged_lod_rows_keep_schema_when_normal_and_failure_mix(tmp_path: Path, failure_first: bool) -> None:
    columns = _lod_result_columns()
    failure = _lod_failure_result(
        65,
        mode="Hybrid",
        use_ctrl=True,
        corr_mode="legacy",
        estimated_progress=10,
        cfg={"pipeline": {"lod_nm_max": 500, "symbol_period_s": 1.0}},
        skipped_reason="timeout",
        timeout_cancelled=True,
    )
    normal = dict(failure)
    normal.update(
        {
            "distance_um": 50,
            "lod_nm": 1200.0,
            "ser_at_lod": 0.01,
            "lod_config_hash": "hash-current",
            "skipped_reason": "",
            "lod_found": True,
            "timeout_cancelled": False,
            "error": "",
        }
    )

    rows = [failure, normal] if failure_first else [normal, failure]
    csv_path = tmp_path / "lod_vs_distance_hybrid.csv"
    for row in rows:
        stage_results.append_row_atomic(csv_path, row, columns)
    stage_results.flush_staged_rows(csv_path)

    written = pd.read_csv(csv_path)
    normal_row = written.loc[written["distance_um"] == 50].iloc[0]
    failure_row = written.loc[written["distance_um"] == 65].iloc[0]

    assert normal_row["lod_config_hash"] == "hash-current"
    assert normal_row["correlation_mode"] == "legacy"
    assert bool(normal_row["lod_found"]) is True
    assert failure_row["correlation_mode"] == "legacy"
    assert bool(failure_row["lod_found"]) is False
    assert "rho_signal_ctrl_used" in written.columns


def test_stage02_csv_resume_requires_matching_lod_fingerprint() -> None:
    assert _lod_csv_row_matches_resume_hash({"lod_config_hash": "hash-current"}, "hash-current", False)
    assert not _lod_csv_row_matches_resume_hash({"lod_config_hash": "hash-old"}, "hash-current", False)
    assert not _lod_csv_row_matches_resume_hash({}, "hash-current", False)
    assert not _lod_csv_row_matches_resume_hash({}, "hash-current", True)


def test_stage02_retry_distances_are_removed_from_existing_lod_rows() -> None:
    df = pd.DataFrame(
        [
            {"distance_um": 25, "lod_nm": 100, "lod_config_hash": "stale"},
            {"distance_um": 50, "lod_nm": 200, "lod_config_hash": "current"},
        ]
    )

    filtered = _drop_lod_resume_retry_distances(df, {25})

    assert filtered["distance_um"].tolist() == [50]


def test_stage02_retry_distance_drop_can_scope_to_ctrl_branch() -> None:
    df = pd.DataFrame(
        [
            {"distance_um": 25, "lod_nm": 100, "use_ctrl": True},
            {"distance_um": 25, "lod_nm": 150, "use_ctrl": False},
            {"distance_um": 50, "lod_nm": 200, "use_ctrl": True},
        ]
    )

    filtered = _drop_lod_resume_retry_distances(df, {25}, use_ctrl=True)

    assert filtered.to_dict("records") == [
        {"distance_um": 25, "lod_nm": 150, "use_ctrl": False},
        {"distance_um": 50, "lod_nm": 200, "use_ctrl": True},
    ]


def test_stage02_canonical_purge_includes_all_scheduled_recomputes() -> None:
    assert _lod_resume_canonical_purge_distances({25}, [50, 75]) == {25, 50, 75}


def test_stage02_lod_done_state_can_authorize_matching_resume_hash() -> None:
    class Backend:
        @staticmethod
        def _compose_correlation_cache_tag(prefix, corr_mode):
            return f"{prefix}-{corr_mode}"

        @staticmethod
        def _lod_state_load(mode, dist, use_ctrl, cache_tag=None):
            assert (mode, dist, use_ctrl, cache_tag) == ("Hybrid", 25.0, True, "d25um-measured")
            return {"done": True, "config_hash": "hash-current"}

    assert _lod_state_matches_resume_hash(
        Backend(),
        mode="Hybrid",
        distance_um=25.0,
        use_ctrl=True,
        corr_mode="measured",
        expected_hash="hash-current",
    )


def test_stage02_lod_resume_seed_progress_counts_matching_seed_cache_hits() -> None:
    class Backend:
        @staticmethod
        def _compose_correlation_cache_tag(prefix, corr_mode):
            return f"{prefix}-{corr_mode}"

        @staticmethod
        def _lod_state_load(mode, dist, use_ctrl, cache_tag=None):
            return {
                "config_hash": "hash-current",
                "tested": {
                    "75": {"k_err": 1, "n_seen": 100},
                    "100": {"k_err": 0, "n_seen": 100},
                },
            }

        @staticmethod
        def read_seed_cache(mode, sweep, value, seed, use_ctrl, cache_tag=None):
            if sweep == "lod_search" and value == 75 and seed in {1, 2}:
                return {"__lod_seed_cache_hash": "hash-current"}
            if sweep == "lod_search" and value == 100 and seed == 1:
                return {"__lod_seed_cache_hash": "hash-old"}
            return None

    assert _lod_resume_seed_progress(
        Backend(),
        mode="Hybrid",
        distance_um=25.0,
        use_ctrl=True,
        corr_mode="measured",
        seeds=[1, 2, 3],
    ) == 2
