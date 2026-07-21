"""Tests for reusable process-pool lifecycle and worker failure handling."""

from analysis import core_analysis_backend as backend_module


class _FakeProcess:
    def __init__(self, alive: bool = True) -> None:
        self.alive = alive
        self.join_calls: list[float] = []
        self.terminate_calls = 0
        self.kill_calls = 0

    def join(self, timeout=None) -> None:
        self.join_calls.append(float(timeout or 0.0))

    def is_alive(self) -> bool:
        return self.alive

    def terminate(self) -> None:
        self.terminate_calls += 1
        self.alive = False

    def kill(self) -> None:
        self.kill_calls += 1
        self.alive = False


class _FakePool:
    def __init__(self, processes=None, raise_on_cancel_futures: bool = False) -> None:
        self._processes = dict(processes or {})
        self.raise_on_cancel_futures = raise_on_cancel_futures
        self.shutdown_calls: list[dict[str, object]] = []

    def shutdown(self, **kwargs) -> None:
        self.shutdown_calls.append(dict(kwargs))
        if self.raise_on_cancel_futures and "cancel_futures" in kwargs:
            raise TypeError("cancel_futures unsupported")


def _reset_global_pool(pool: backend_module.GlobalProcessPool) -> None:
    pool._pool = None
    pool._max_workers = None
    pool._detached_processes = []


def test_global_process_pool_shutdown_is_bounded_and_forces_lingering_workers() -> None:
    pool = backend_module.GlobalProcessPool()
    _reset_global_pool(pool)
    lingering = _FakeProcess(alive=True)
    exited = _FakeProcess(alive=False)
    fake_pool = _FakePool({1: lingering, 2: exited})

    pool._pool = fake_pool
    pool._max_workers = 2

    pool.shutdown(timeout_s=0.0)

    assert fake_pool.shutdown_calls == [{"wait": False, "cancel_futures": True}]
    assert lingering.terminate_calls == 1
    assert lingering.kill_calls == 0
    assert exited.terminate_calls == 0
    assert pool._pool is None
    assert pool._max_workers is None


def test_global_process_pool_shutdown_falls_back_without_cancel_futures() -> None:
    pool = backend_module.GlobalProcessPool()
    _reset_global_pool(pool)
    fake_pool = _FakePool(raise_on_cancel_futures=True)

    pool._pool = fake_pool
    pool._max_workers = 2

    pool.shutdown(timeout_s=0.0)

    assert fake_pool.shutdown_calls == [
        {"wait": False, "cancel_futures": True},
        {"wait": False},
    ]
    assert pool._pool is None
    assert pool._max_workers is None


def test_global_process_pool_cancel_pending_detaches_shutdown_executor() -> None:
    pool = backend_module.GlobalProcessPool()
    _reset_global_pool(pool)
    lingering = _FakeProcess(alive=True)
    fake_pool = _FakePool({1: lingering})

    pool._pool = fake_pool
    pool._max_workers = 2

    pool.cancel_pending()

    assert fake_pool.shutdown_calls == [{"wait": False, "cancel_futures": True}]
    assert pool._pool is None
    assert pool._max_workers is None
    assert pool._detached_processes == [lingering]


def test_global_process_pool_force_kill_terminates_detached_cancelled_workers() -> None:
    pool = backend_module.GlobalProcessPool()
    _reset_global_pool(pool)
    lingering = _FakeProcess(alive=True)
    fake_pool = _FakePool({1: lingering})

    pool._pool = fake_pool
    pool._max_workers = 2

    pool.cancel_pending()
    pool.force_kill()

    assert lingering.terminate_calls == 1
    assert pool._pool is None
    assert pool._max_workers is None
    assert pool._detached_processes == []
