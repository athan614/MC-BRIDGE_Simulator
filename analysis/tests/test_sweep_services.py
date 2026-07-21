"""Tests for parameter-sweep preparation, execution, retries, and resume integrity."""

import sys
import threading
import types
from concurrent.futures import Future
from pathlib import Path

import pytest

from analysis import core_analysis_backend as backend_module
from analysis.services import sweeps


class _FakeBackend:
    def __init__(self) -> None:
        self.memory = (1.0, 8.0, 8.0)

    def _measure_rho_for_seed(self, cfg, mode):
        return 0.25

    def check_memory_usage(self):
        return self.memory

    def run_sequence(self, cfg):
        return {
            "rho_signal_ctrl": 0.4,
            "rho_pre_ctrl": 0.1,
            "rho_post_ctrl": 0.2,
            "noise_rho_measured": 0.3,
        }

    def estimate_isi_overlap_ratio(self, cfg):
        return 0.15

    def compute_isi_memory_symbols(self, cfg, dist, ts, win, eps=1e-3, max_symbols=60):
        return 7

    def calculate_dynamic_symbol_period(self, dist, cfg):
        return 5.0 + float(dist) / 10.0

    def _enforce_min_window(self, cfg, ts):
        return ts * 0.9


def test_apply_sweep_param_updates_distance_dependent_fields() -> None:
    backend = _FakeBackend()
    cfg = {
        "pipeline": {"distance_um": 25.0, "time_window_s": 0.0, "enable_isi": True},
        "detection": {},
        "analysis": {},
    }
    sweeps.apply_sweep_param(backend, cfg, "pipeline.distance_um", 40.0)
    assert cfg["pipeline"]["distance_um"] == 40.0
    assert cfg["pipeline"]["symbol_period_s"] == 9.0
    assert cfg["detection"]["decision_window_s"] == 8.1
    assert cfg["pipeline"]["isi_memory_symbols"] == 7


def test_apply_sweep_param_rejects_fractional_isi_cap() -> None:
    backend = _FakeBackend()
    cfg = {
        "pipeline": {
            "distance_um": 25.0,
            "time_window_s": 0.0,
            "enable_isi": True,
            "isi_memory_cap_symbols": 10.5,
        },
        "detection": {},
        "analysis": {},
    }

    with pytest.raises(ValueError, match="isi_memory_cap_symbols"):
        sweeps.apply_sweep_param(backend, cfg, "pipeline.distance_um", 40.0)


def test_resolve_sweep_folder_maps_known_parameters() -> None:
    assert sweeps.resolve_sweep_folder("pipeline.Nm_per_symbol") == "ser_vs_nm"
    assert sweeps.resolve_sweep_folder("pipeline.distance_um") == "lod_vs_distance"
    assert sweeps.resolve_sweep_folder("pipeline.guard_factor") == "isi_tradeoff"


def test_worker_label_formats_mode_ctrl_point_and_seed() -> None:
    label = sweeps._worker_label(
        mode_name="Hybrid",
        use_ctrl=False,
        sweep_name="SER vs Nm",
        sweep_param="pipeline.Nm_per_symbol",
        value=1500.0,
        seed=7,
    )

    assert label == "Hybrid | CTRL off | SER vs Nm | Nm=1500 | seed 7"


def test_run_single_instance_attaches_runtime_metadata() -> None:
    backend = _FakeBackend()
    cfg = {
        "pipeline": {
            "modulation": "CSK",
            "use_control_channel": True,
            "enable_isi": True,
            "symbol_period_s": 4.0,
            "distance_um": 50.0,
            "isi_memory_cap_symbols": 10,
        },
        "detection": {"decision_window_s": 3.5},
        "analysis": {},
    }
    result = sweeps.run_single_instance(backend, cfg, seed=3, attach_isi_meta=True)
    assert result is not None
    assert result["rho_signal_ctrl_measured"] == 0.25
    assert result["rho_cc_used"] == 0.2
    assert result["rho_cc_measured"] == 0.3
    assert result["isi_enabled"] is True
    assert result["isi_memory_symbols"] == 7


def test_run_single_instance_rejects_fractional_explicit_isi_memory() -> None:
    backend = _FakeBackend()
    cfg = {
        "pipeline": {
            "modulation": "CSK",
            "use_control_channel": True,
            "enable_isi": True,
            "symbol_period_s": 4.0,
            "distance_um": 50.0,
            "isi_memory_symbols": 2.5,
        },
        "detection": {"decision_window_s": 3.5},
        "analysis": {},
    }

    assert sweeps.run_single_instance(backend, cfg, seed=3, attach_isi_meta=True) is None


def test_run_param_seed_combo_accepts_backend_module_name() -> None:
    module_name = "analysis.tests._fake_sweep_backend"
    fake_backend = types.ModuleType(module_name)
    writes: list[dict[str, object]] = []

    def _apply_sweep_param(cfg, param_name, param_value):
        section, field = param_name.split(".", 1)
        cfg.setdefault(section, {})[field] = param_value

    def _cached_sanitized_freeze_payload(cfg_base, param_name, param_value, payload, keep_window=True):
        return None

    def _apply_thresholds_into_cfg(cfg, thresholds):
        cfg.setdefault("_thresholds_applied", {}).update(thresholds)

    def calibrate_thresholds_cached(cfg, seeds, recalibrate):
        return {}

    def _warn_synthetic_noise(message):
        return None

    def run_single_instance(cfg, seed, attach_isi_meta=True):
        return {"errors": 0, "modulation": cfg["pipeline"]["modulation"]}

    def _json_safe(result):
        return result

    def write_seed_cache(mode, sweep_name, param_value, seed, result_safe, eff_use_ctrl, cache_tag):
        writes.append(
            {
                "mode": mode,
                "sweep_name": sweep_name,
                "param_value": param_value,
                "seed": seed,
                "result": dict(result_safe),
                "use_ctrl": eff_use_ctrl,
                "cache_tag": cache_tag,
            }
        )

    fake_backend._apply_sweep_param = _apply_sweep_param
    fake_backend._cached_sanitized_freeze_payload = _cached_sanitized_freeze_payload
    fake_backend._apply_thresholds_into_cfg = _apply_thresholds_into_cfg
    fake_backend.calibrate_thresholds_cached = calibrate_thresholds_cached
    fake_backend._warn_synthetic_noise = _warn_synthetic_noise
    fake_backend.run_single_instance = run_single_instance
    fake_backend._json_safe = _json_safe
    fake_backend.write_seed_cache = write_seed_cache
    sys.modules[module_name] = fake_backend

    try:
        cfg = {
            "pipeline": {
                "modulation": "Hybrid",
                "Nm_per_symbol": 50.0,
                "use_control_channel": True,
            },
            "detection": {},
            "_lod_seed_cache_hash": "hash-current",
        }
        result = sweeps.run_param_seed_combo(
            module_name,
            cfg,
            "pipeline.Nm_per_symbol",
            500.0,
            7,
            thresholds_override={},
            sweep_name="ser_vs_nm",
        )
    finally:
        sys.modules.pop(module_name, None)

    assert result is not None
    assert result["__seed"] == 7
    assert result["errors"] == 0
    assert writes
    assert writes[0]["seed"] == 7
    assert writes[0]["result"]["__seed"] == 7
    assert writes[0]["result"]["__lod_seed_cache_hash"] == "hash-current"


def test_execute_value_seed_jobs_submits_backend_name_to_pool() -> None:
    class _FakeBar:
        def __init__(self) -> None:
            self.count = 0

        def update(self, amount: int) -> None:
            self.count += int(amount)

    class _RecordingPool:
        def __init__(self) -> None:
            self.calls: list[tuple[object, tuple[object, ...], dict[str, object]]] = []

        def submit(self, fn, *args, **kwargs):
            self.calls.append((fn, args, kwargs))
            future: Future = Future()
            future.set_result({"errors": 0})
            return future

    class _FakeGlobalPool:
        def __init__(self, pool: _RecordingPool) -> None:
            self._pool = pool
            self._max_workers = 1

        def get_pool(self):
            return self._pool

    pool = _RecordingPool()
    backend = types.SimpleNamespace(
        __name__="analysis.core_analysis_backend",
        global_pool=_FakeGlobalPool(pool),
        CPU_COUNT=1,
        DEFAULT_SEED_TIMEOUT_RETRIES=1,
        DEFAULT_SEED_RESTART_LIMIT=1,
        CANCEL=threading.Event(),
        read_seed_cache=lambda *args, **kwargs: None,
        _wilson_halfwidth=lambda k, n: 1.0,
    )
    job_bar = _FakeBar()

    outcome = sweeps.execute_value_seed_jobs(
        backend,
        cfg={
            "pipeline": {
                "use_control_channel": True,
                "sequence_length": 16,
            },
            "_stage13_target_ci": 0.0,
        },
        seeds=[11],
        value=500.0,
        sweep_param="pipeline.Nm_per_symbol",
        sweep_name="SER vs Nm (Hybrid)",
        resume=False,
        debug_calibration=False,
        recalibrate=False,
        thresholds_override={},
        freeze_snapshot=None,
        effective_cache_tag=None,
        sweep_folder="ser_vs_nm",
        mode_name="Hybrid",
        pm=None,
        job_bar=job_bar,
        inline_done=0,
    )

    assert pool.calls
    submitted_args = pool.calls[0][1]
    assert submitted_args[0] == "analysis.core_analysis_backend"
    assert outcome.cancelled is False
    assert outcome.results[0]["__seed"] == 11
    assert job_bar.count == 1


def test_count_done_seed_jobs_requires_matching_sweep_resume_hash() -> None:
    class _Backend:
        def _value_key(self, value):
            return f"{float(value):.10g}"

        def read_seed_cache(self, *_args, **_kwargs):
            return {"__sweep_resume_hash": "stale"}

    done = sweeps.count_done_seed_jobs(
        _Backend(),
        sweep_values=[500.0],
        seeds=[11],
        completed_values=set(),
        mode_name="Hybrid",
        sweep_folder="ser_vs_nm",
        use_ctrl=True,
        effective_cache_tag="tag-current",
        resume_hashes={"500": "current"},
    )

    assert done == 0


def test_count_done_seed_jobs_uses_effective_ctrl_per_value() -> None:
    reads: list[bool] = []

    class _Backend:
        def _value_key(self, value):
            return f"{float(value):.10g}"

        def read_seed_cache(self, _mode, _sweep, _value, _seed, use_ctrl, _cache_tag):
            reads.append(bool(use_ctrl))
            return {"__sweep_resume_hash": "current"}

    done = sweeps.count_done_seed_jobs(
        _Backend(),
        sweep_values=[500.0],
        seeds=[11],
        completed_values=set(),
        mode_name="Hybrid",
        sweep_folder="ser_vs_nm",
        use_ctrl=True,
        effective_cache_tag="tag-current",
        resume_hashes={"500": "current"},
        use_ctrl_by_value={"500": False},
    )

    assert done == 1
    assert reads == [False]


def test_prepare_sweep_execution_ignores_completed_values_without_resume(tmp_path) -> None:
    class _Backend:
        def __init__(self) -> None:
            self.load_calls = 0

        def flush_staged_rows(self, _path):
            return None

        def _value_key(self, value):
            return f"{float(value):.10g}"

        def _get_correlation_mode(self, _cfg):
            return "empirical"

        def _compose_correlation_cache_tag(self, cache_tag, corr_mode):
            return f"{cache_tag}__corr_{corr_mode}" if cache_tag else f"corr_{corr_mode}"

        def _apply_sweep_param(self, cfg, param, value):
            section, field = param.split(".", 1)
            cfg.setdefault(section, {})[field] = value

        def calibrate_thresholds_cached(self, _cfg, _seeds, _recalibrate):
            return {}

        def _json_safe(self, payload):
            return payload

        def load_completed_values(self, *_args, **_kwargs):
            self.load_calls += 1
            return {"500"}

    backend = _Backend()
    csv_path = tmp_path / "ser.csv"
    csv_path.write_text("placeholder\n", encoding="utf-8")
    cfg = {"pipeline": {"modulation": "Hybrid", "use_control_channel": True, "sequence_length": 16}}

    prep = sweeps.prepare_sweep_execution(
        backend,
        cfg,
        [11],
        "pipeline.Nm_per_symbol",
        [500.0],
        csv_path,
        resume=False,
        cache_tag=None,
        recalibrate=False,
    )

    assert backend.load_calls == 0
    assert prep.completed_values == set()
    assert prep.values_to_run == [500.0]


def test_load_completed_values_requires_matching_sweep_config_hash(tmp_path) -> None:
    csv_path = tmp_path / "ser.csv"
    csv_path.write_text(
        "\n".join(
            [
                "pipeline_Nm_per_symbol,use_ctrl,correlation_mode,transport_model_version,electrical_noise_model_version,rng_stream_schema_version,sweep_config_hash",
                f"500,True,empirical,{backend_module.TRANSPORT_MODEL_VERSION},{backend_module.ELECTRICAL_NOISE_MODEL_VERSION},{backend_module.RNG_STREAM_SCHEMA_VERSION},stale",
                f"1000,True,empirical,{backend_module.TRANSPORT_MODEL_VERSION},{backend_module.ELECTRICAL_NOISE_MODEL_VERSION},{backend_module.RNG_STREAM_SCHEMA_VERSION},current-1000",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    completed = backend_module.load_completed_values(
        csv_path,
        "pipeline_Nm_per_symbol",
        True,
        correlation_mode="empirical",
        resume_hash_by_value={"500": "current-500", "1000": "current-1000"},
    )

    assert completed == {"1000"}


def test_timeout_retry_preserves_effective_cache_tag_for_resume() -> None:
    source = Path("analysis/services/sweeps.py").read_text(encoding="utf-8")

    assert 'retry_tag = f"{effective_cache_tag}_retry"' not in source
    assert "cache_tag=effective_cache_tag" in source


def test_execute_value_seed_jobs_timeout_retry_submits_original_cache_tag() -> None:
    class _FakeBar:
        def __init__(self) -> None:
            self.count = 0

        def update(self, amount: int) -> None:
            self.count += int(amount)

    class _TimeoutThenSuccessPool:
        def __init__(self) -> None:
            self.calls: list[tuple[object, tuple[object, ...], dict[str, object]]] = []

        def submit(self, fn, *args, **kwargs):
            self.calls.append((fn, args, kwargs))
            future: Future = Future()
            if len(self.calls) > 1:
                future.set_result({"errors": 0})
            return future

    class _FakeGlobalPool:
        def __init__(self, pool: _TimeoutThenSuccessPool) -> None:
            self._pool = pool
            self._max_workers = 1

        def get_pool(self, *args, **kwargs):
            return self._pool

    pool = _TimeoutThenSuccessPool()
    backend = types.SimpleNamespace(
        __name__="analysis.core_analysis_backend",
        global_pool=_FakeGlobalPool(pool),
        CPU_COUNT=1,
        DEFAULT_SEED_TIMEOUT_RETRIES=1,
        DEFAULT_SEED_RESTART_LIMIT=1,
        CANCEL=threading.Event(),
        read_seed_cache=lambda *args, **kwargs: None,
        _wilson_halfwidth=lambda k, n: 1.0,
    )

    outcome = sweeps.execute_value_seed_jobs(
        backend,
        cfg={
            "pipeline": {
                "use_control_channel": True,
                "sequence_length": 16,
            },
            "_stage13_target_ci": 0.0,
            "_nonlod_watchdog_secs": 1,
        },
        seeds=[11],
        value=500.0,
        sweep_param="pipeline.Nm_per_symbol",
        sweep_name="SER vs Nm (Hybrid)",
        resume=False,
        debug_calibration=False,
        recalibrate=False,
        thresholds_override={},
        freeze_snapshot=None,
        effective_cache_tag="tag-current",
        sweep_folder="ser_vs_nm",
        mode_name="Hybrid",
        pm=None,
        job_bar=_FakeBar(),
        inline_done=0,
    )

    assert len(pool.calls) == 2
    assert pool.calls[0][2]["cache_tag"] == "tag-current"
    assert pool.calls[1][2]["cache_tag"] == "tag-current"
    assert outcome.cancelled is False
    assert outcome.results[0]["__seed"] == 11


def test_execute_value_seed_jobs_early_stop_reports_uncancelled_running_futures(capsys) -> None:
    class _FakeBar:
        def __init__(self) -> None:
            self.count = 0

        def update(self, amount: int) -> None:
            self.count += int(amount)

    class _EarlyStopPool:
        def __init__(self) -> None:
            self.calls = 0

        def submit(self, fn, *args, **kwargs):
            self.calls += 1
            future: Future = Future()
            if self.calls == 1:
                future.set_result({"errors": 0})
            else:
                assert future.set_running_or_notify_cancel()
            return future

    class _FakeGlobalPool:
        def __init__(self, pool: _EarlyStopPool) -> None:
            self._pool = pool
            self._max_workers = 2

        def get_pool(self):
            return self._pool

    pool = _EarlyStopPool()
    backend = types.SimpleNamespace(
        __name__="analysis.core_analysis_backend",
        global_pool=_FakeGlobalPool(pool),
        CPU_COUNT=2,
        DEFAULT_SEED_TIMEOUT_RETRIES=1,
        DEFAULT_SEED_RESTART_LIMIT=1,
        CANCEL=threading.Event(),
        read_seed_cache=lambda *args, **kwargs: None,
        _wilson_halfwidth=lambda k, n: 0.0,
    )
    job_bar = _FakeBar()

    outcome = sweeps.execute_value_seed_jobs(
        backend,
        cfg={
            "pipeline": {
                "use_control_channel": True,
                "sequence_length": 16,
            },
            "_stage13_target_ci": 0.5,
            "_stage13_min_ci_seeds": 1,
        },
        seeds=[11, 12],
        value=500.0,
        sweep_param="pipeline.Nm_per_symbol",
        sweep_name="SER vs Nm (Hybrid)",
        resume=False,
        debug_calibration=False,
        recalibrate=False,
        thresholds_override={},
        freeze_snapshot=None,
        effective_cache_tag=None,
        sweep_folder="ser_vs_nm",
        mode_name="Hybrid",
        pm=None,
        job_bar=job_bar,
        inline_done=0,
    )

    captured = capsys.readouterr()

    assert pool.calls == 2
    assert outcome.cancelled is False
    assert outcome.results[0]["__seed"] == 11
    assert job_bar.count == 2
    assert "Early stop" in captured.out
    assert "already-running future(s) could not be cancelled" in captured.out
