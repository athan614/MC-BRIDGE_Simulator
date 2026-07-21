"""Tests for limit-of-detection service orchestration and persisted state."""

import json

import pandas as pd

from analysis.services import lod


def test_default_bracket_from_guess_stays_within_bounds() -> None:
    lower, upper = lod.default_bracket_from_guess(1000.0, 50.0, 50, 5000)
    assert 50 <= lower < upper <= 5000


def test_predict_lod_from_history_returns_guess_and_bracket() -> None:
    history = [
        {"distance_um": 25.0, "nm": 400.0, "ser": 0.20, "n_seen": 500.0},
        {"distance_um": 45.0, "nm": 800.0, "ser": 0.05, "n_seen": 500.0},
        {"distance_um": 55.0, "nm": 1000.0, "ser": 0.025, "n_seen": 500.0},
        {"distance_um": 65.0, "nm": 1400.0, "ser": 0.015, "n_seen": 500.0},
        {"distance_um": 85.0, "nm": 2600.0, "ser": 0.004, "n_seen": 500.0},
    ]
    guess, bracket = lod.predict_lod_from_history(55.0, history, 0.02, 50, 5000)
    assert guess is not None
    assert bracket is not None
    assert 50 <= bracket[0] < bracket[1] <= 5000


def test_extend_history_with_lod_rows_extracts_valid_entries() -> None:
    df = pd.DataFrame(
        [
            {"distance_um": 50, "lod_nm": 1200, "ser_at_lod": 0.01, "symbols_evaluated": 5000},
            {"distance_um": 75, "lod_nm": float("nan"), "ser_at_lod": 0.02, "symbols_evaluated": 5000},
        ]
    )
    history = []
    lod.extend_history_with_lod_rows(history, df)
    assert len(history) == 1
    assert history[0]["distance_um"] == 50.0


def test_normalize_lod_trace_entries_filters_invalid_rows() -> None:
    entries = [
        {"nm": 1000, "ser": 0.02, "n_seen": 100, "k_err": 2, "phase": "search"},
        {"nm": -1, "ser": 0.02},
    ]
    normalized = lod.normalize_lod_trace_entries(50.0, entries)
    assert len(normalized) == 1
    assert normalized[0]["distance_um"] == 50.0


def test_lod_history_cache_round_trip(tmp_path) -> None:
    entries = [{"distance_um": 50.0, "nm": 1000.0, "ser": 0.02, "n_seen": 100.0}]
    lod.append_lod_history_cache(tmp_path, "CSK", True, "_demo", entries, json_safe_fn=lambda payload: payload)
    loaded = lod.load_lod_history_cache(tmp_path, "CSK", True, "_demo")
    assert loaded == entries
    cache_path = lod.lod_history_cache_path(tmp_path, "CSK", True, "_demo")
    payload = json.loads(cache_path.read_text(encoding="utf-8").strip())
    assert payload["nm"] == 1000.0


def test_validate_and_fix_bracket_marks_all_seed_failures_as_simulation_failed() -> None:
    class Backend:
        LOD_DEBUG_ENABLED = False

        @staticmethod
        def run_param_seed_combo(*_args, **_kwargs):
            return None

    cfg = {
        "pipeline": {
            "distance_um": 25.0,
            "modulation": "MoSK",
            "sequence_length": 10,
        }
    }

    _, _, skip_reason = lod.validate_and_fix_bracket(
        Backend(),
        cfg,
        nm_min=100,
        nm_max=200,
        nm_ceiling=1000,
        target_ser=0.01,
        seeds=[1, 2, 3],
    )

    assert skip_reason == "simulation_failed"


def test_validate_and_fix_bracket_confirms_zero_error_undersampled_upper_bound() -> None:
    class Backend:
        LOD_DEBUG_ENABLED = False

        def __init__(self) -> None:
            self.calls: list[tuple[int, int]] = []

        def run_param_seed_combo(self, cfg_test, *_args, **_kwargs):
            nm = int(cfg_test["pipeline"]["Nm_per_symbol"])
            seq_len = int(cfg_test["pipeline"]["sequence_length"])
            self.calls.append((nm, seq_len))
            errors = 0 if nm == 200 else max(1, int(seq_len * 0.2))
            return {"errors": errors, "sequence_length": seq_len}

    backend = Backend()
    cfg = {
        "pipeline": {
            "distance_um": 25.0,
            "modulation": "MoSK",
            "sequence_length": 100,
            "lod_nm_min": 50,
        }
    }

    nm_min, nm_max, skip_reason = lod.validate_and_fix_bracket(
        backend,
        cfg,
        nm_min=100,
        nm_max=200,
        nm_ceiling=1000,
        target_ser=0.01,
        seeds=[1, 2, 3],
    )

    assert (nm_min, nm_max, skip_reason) == (100, 200, None)
    assert (200, 400) in backend.calls


def test_validate_and_fix_bracket_respects_configured_nm_floor() -> None:
    class Backend:
        LOD_DEBUG_ENABLED = False

        def __init__(self) -> None:
            self.calls: list[int] = []

        def run_param_seed_combo(self, cfg_test, *_args, **_kwargs):
            nm = int(cfg_test["pipeline"]["Nm_per_symbol"])
            self.calls.append(nm)
            seq_len = int(cfg_test["pipeline"]["sequence_length"])
            return {"errors": 0, "sequence_length": seq_len}

    backend = Backend()
    cfg = {
        "pipeline": {
            "distance_um": 25.0,
            "modulation": "MoSK",
            "sequence_length": 100,
            "lod_nm_min": 120,
        }
    }

    nm_min, _, _ = lod.validate_and_fix_bracket(
        backend,
        cfg,
        nm_min=100,
        nm_max=300,
        nm_ceiling=1000,
        target_ser=0.01,
        seeds=[1, 2, 3],
    )

    assert nm_min == 120
    assert min(backend.calls) == 120


def test_validate_and_fix_bracket_accepts_floor_candidate_when_floor_meets_target() -> None:
    class Backend:
        LOD_DEBUG_ENABLED = False

        def __init__(self) -> None:
            self.calls: list[int] = []

        def run_param_seed_combo(self, cfg_test, *_args, **_kwargs):
            nm = int(cfg_test["pipeline"]["Nm_per_symbol"])
            self.calls.append(nm)
            seq_len = int(cfg_test["pipeline"]["sequence_length"])
            return {"errors": 0, "sequence_length": seq_len}

    backend = Backend()
    cfg = {
        "pipeline": {
            "distance_um": 25.0,
            "modulation": "MoSK",
            "sequence_length": 100,
            "lod_nm_min": 120,
        }
    }

    nm_min, nm_max, skip_reason = lod.validate_and_fix_bracket(
        backend,
        cfg,
        nm_min=120,
        nm_max=300,
        nm_ceiling=1000,
        target_ser=0.01,
        seeds=[1, 2, 3],
    )

    assert (nm_min, nm_max, skip_reason) == (120, 120, None)
    assert set(backend.calls) == {120}


def test_validate_and_fix_bracket_exhausts_only_after_testing_ceiling() -> None:
    class Backend:
        LOD_DEBUG_ENABLED = False

        def __init__(self) -> None:
            self.calls: list[int] = []

        def run_param_seed_combo(self, cfg_test, *_args, **_kwargs):
            nm = int(cfg_test["pipeline"]["Nm_per_symbol"])
            self.calls.append(nm)
            seq_len = int(cfg_test["pipeline"]["sequence_length"])
            return {"errors": max(1, int(seq_len * 0.2)), "sequence_length": seq_len}

    backend = Backend()
    cfg = {
        "_lod_bracket_confirm_seq_len": 100,
        "pipeline": {
            "distance_um": 65.0,
            "modulation": "MoSK",
            "sequence_length": 100,
            "lod_nm_min": 50,
        },
    }

    nm_min, nm_max, skip_reason = lod.validate_and_fix_bracket(
        backend,
        cfg,
        nm_min=100,
        nm_max=150,
        nm_ceiling=600,
        target_ser=0.01,
        seeds=[1],
    )

    assert (nm_min, nm_max, skip_reason) == (100, 600, "nm_ceiling_exhausted")
    assert 600 in backend.calls


def test_validate_and_fix_bracket_reuses_hashed_seed_cache() -> None:
    class Backend:
        LOD_DEBUG_ENABLED = False

        def __init__(self) -> None:
            self.read_calls: list[tuple[int, int, int]] = []

        @staticmethod
        def _lod_config_hash(cfg_hash, target_ser, seeds):
            extra = cfg_hash.get("_resume_phase_extra", {})
            return f"hash-{extra.get('nm')}-{extra.get('sequence_length')}"

        def read_seed_cache(self, mode, sweep, value, seed, use_ctrl, cache_tag=None):
            seq_len = 100
            self.read_calls.append((int(value), int(seed), seq_len))
            errors = 20 if int(value) == 100 else 0
            return {
                "__lod_seed_cache_hash": f"hash-{int(value)}-{seq_len}",
                "errors": errors,
                "sequence_length": seq_len,
            }

        @staticmethod
        def run_param_seed_combo(*_args, **_kwargs):
            raise AssertionError("cached bracket validation seeds should be reused")

    backend = Backend()
    cfg = {
        "_lod_bracket_confirm_seq_len": 100,
        "pipeline": {
            "distance_um": 25.0,
            "modulation": "MoSK",
            "sequence_length": 100,
            "lod_nm_min": 50,
            "use_control_channel": True,
        },
    }

    nm_min, nm_max, skip_reason = lod.validate_and_fix_bracket(
        backend,
        cfg,
        nm_min=100,
        nm_max=200,
        nm_ceiling=1000,
        target_ser=0.01,
        seeds=[1, 2, 3],
        cache_tag="d25um-measured",
    )

    assert (nm_min, nm_max, skip_reason) == (100, 200, None)
    assert backend.read_calls == [
        (100, 1, 100),
        (100, 2, 100),
        (100, 3, 100),
        (200, 1, 100),
        (200, 2, 100),
        (200, 3, 100),
    ]
