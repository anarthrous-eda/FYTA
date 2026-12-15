"""Device control of the coupled air iteration and its CUDA fallback."""
import weakref

import numpy as np
import pytest

from fyta.cfd import fv3d, gpu, gpu_fv3d, gpu_loop
from tests.test_cfd_precision_gpu import _cube

pytestmark = pytest.mark.skipif(not gpu.available(), reason="requires CUDA")


def _solve(case, session, previous=None):
    events = []
    checks = []

    def cancelled():
        checks.append(1)
        return len(checks) == 3

    result = fv3d.solve(case, init=previous, device="gpu", _card=session, precision="single",
                        max_iter=8, on_iter=lambda *e: events.append(e), should_stop=cancelled)
    assert len(checks) == result.iterations == len(events) == 3
    return result


def _assert_equal(a, b):
    for key in ("u", "v", "w", "p", "T", "history"):
        np.testing.assert_array_equal(getattr(a, key), getattr(b, key), err_msg=key)


def test_unavailable_runtime_keeps_the_normal_gpu_equations(monkeypatch):
    def unavailable():
        raise NotImplementedError("conditional nodes unavailable")

    monkeypatch.setattr(gpu_loop, "_runtime", unavailable)
    case = _cube(n=9)
    simple = _solve(case, None)
    _assert_equal(_solve(case, gpu_fv3d.CoupledSession()), simple)


@pytest.mark.parametrize("fallback", [False, True])
def test_session_empties_graph_scratch_pools_on_release(monkeypatch, fallback):
    # Hold each private pool for inspection, but not its parent graph.
    # A free block still reserves device memory until the pool is trimmed.
    pools = []
    create = gpu._graph_pool

    def track(owner):
        pool, backing = create(owner)
        pool.malloc(4096)
        pools.append(pool)
        return pool, backing

    monkeypatch.setattr(gpu, "_graph_pool", track)
    if fallback:
        monkeypatch.setattr(gpu_loop, "prepare", lambda *a, **kw: None)
    session = gpu_fv3d.CoupledSession()
    _solve(_cube(n=9), session)
    assert any(p.total_bytes() for p in pools)
    session.clear()
    assert all(p.total_bytes() == 0 for p in pools)


def test_captured_equations_survive_trim_and_release_on_clear(monkeypatch):
    if gpu._cp.cuda.runtime.driverGetVersion() < 12040:
        pytest.skip("requires CUDA 12.4")
    try:
        gpu_loop._runtime()
    except (ImportError, OSError, AttributeError, NotImplementedError):
        pytest.skip("requires the matching CUDA graph runtime")

    owners = []
    launch = gpu_loop.DeviceLoop.launch

    def check(owner):
        owners.append(weakref.ref(owner))
        owner._pool.free_all_blocks()
        for pool in owner._extra_pools:
            pool.free_all_blocks()
        launch(owner)

    monkeypatch.setattr(gpu_loop.DeviceLoop, "launch", check)
    case = _cube(n=9)
    session = gpu_fv3d.CoupledSession()
    actual = reference = None
    for _ in range(2):
        case.q[1, 2, 3] += 0.2
        case.sides[0].t += 0.1
        reference = _solve(case, None, reference)
        actual = _solve(case, session, actual)
        _assert_equal(actual, reference)
    assert len(owners) == 6 and all(ref() is owners[0]() for ref in owners)
    session.clear()
    assert owners[0]() is None


@pytest.mark.parametrize("precision", ["single", "double"])
def test_recorded_windows_stop_at_the_same_strict_threshold(monkeypatch, precision):
    case = _cube(n=9)
    session = gpu_fv3d.CoupledSession()
    calls = []
    run = gpu_loop._Window.run

    def observe(self, plan, *args):
        plan._pool.free_all_blocks()
        data = run(self, plan, *args)
        calls.append(len(data))
        return data

    monkeypatch.setattr(gpu_loop._Window, "run", observe)
    options = {"max_iter": 32, "precision": precision, "device": "gpu", "variable_properties": True}
    full = fv3d.solve(case, tol=0.0, **options)
    actual = fv3d.solve(case, tol=0.0, _card=session, **options)
    _assert_equal(full, actual)
    if not calls:
        pytest.skip("requires nested CUDA graph loops")
    assert calls == [25, 7]
    # Equality at the first possible stop must continue. One more bit
    # on the same residual must stop before a seventh step is taken.
    limit = max(full.history[5])
    for tol in (limit, np.nextafter(limit, np.inf)):
        calls.clear()
        expected = fv3d.solve(case, tol=tol, **options)
        actual = fv3d.solve(case, tol=tol, _card=session, **options)
        _assert_equal(expected, actual)
        assert actual.iterations == sum(calls) == expected.iterations
        assert (actual.iterations == 6) == (tol > limit)
        assert actual.converged == expected.converged


def test_cancel_discards_the_whole_queued_window():
    from fyta.analysis import Cancelled

    case = _cube(n=9)
    session = gpu_fv3d.CoupledSession(cancel_raises=True)
    start = fv3d.solve(case, device="gpu", max_iter=12, _card=session)

    def cancel():
        raise Cancelled()

    with pytest.raises(Cancelled):
        fv3d.solve(case, device="gpu", max_iter=12, init=start, _card=session, should_stop=cancel)
    assert session.previous is None
    reference = fv3d.solve(case, device="gpu", max_iter=12, init=start)
    actual = fv3d.solve(case, device="gpu", max_iter=12, init=start, _card=session)
    _assert_equal(reference, actual)


def test_rejected_outer_loop_retries_a_single_step_graph(monkeypatch):
    case = _cube(n=9)
    attempts = []
    build = gpu_loop.DeviceLoop

    def capture(equations, finish, *, changes=None, momentum=None):
        if momentum is not None:
            raise RuntimeError("no overlap")
        attempts.append(changes is not None)
        if changes is not None:
            raise RuntimeError("no nested loops")
        return build(equations, finish)

    monkeypatch.setattr(gpu_loop, "DeviceLoop", capture)
    session = gpu_fv3d.CoupledSession()
    reference = fv3d.solve(case, device="gpu", max_iter=13)
    actual = fv3d.solve(case, device="gpu", max_iter=13, _card=session)
    _assert_equal(reference, actual)
    assert attempts == [True, False]


@pytest.mark.parametrize("precision", ["single", "double"])
def test_independent_velocities_keep_private_storage_across_windows(monkeypatch, precision):
    case = _cube(n=9)
    session = gpu_fv3d.CoupledSession()
    launch = gpu_loop.DeviceLoop.launch
    owners = []

    def trim(owner):
        if owner._extra_pools:
            owners.append(weakref.ref(owner))
            pools = [owner._pool, *owner._extra_pools]
            assert len(set(map(id, pools))) == 3
            for pool in pools:
                pool.free_all_blocks()
        launch(owner)

    monkeypatch.setattr(gpu_loop.DeviceLoop, "launch", trim)
    actual = reference = None
    for _ in range(2):
        case.q[1, 2, 3] += 0.2
        case.sides[0].t += 0.1
        reference = fv3d.solve(case, device="gpu", init=reference, precision=precision,
                               max_iter=27, tol=0, variable_properties=True)
        actual = fv3d.solve(case, device="gpu", init=actual, precision=precision,
                            max_iter=27, tol=0, variable_properties=True, _card=session)
        _assert_equal(actual, reference)
    if not owners:
        pytest.skip("requires independent CUDA graph branches")
    assert all(ref() is owners[0]() for ref in owners)
    session.clear()
    assert owners[0]() is None


@pytest.mark.parametrize("failure", ["budget", "allocation", "capture"])
def test_overlap_failure_releases_the_private_workspaces(monkeypatch, failure):
    case = _cube(n=9)
    reference = _solve(case, None)
    prepare = gpu_loop.prepare
    capture = gpu_loop.DeviceLoop
    empty = gpu._cp.empty
    attempts = []
    allocations = []
    private = []

    def allocate(shape, *args, **kwargs):
        if isinstance(shape, tuple) and len(shape) == 2 and shape[0] == 19:
            allocations.append(shape)
            if failure == "allocation" and len(allocations) == 2:
                raise MemoryError("second private workspace unavailable")
        return empty(shape, *args, **kwargs)

    def reject(equations, finish, *, changes=None, momentum=None):
        if momentum is not None:
            raise RuntimeError("independent branches unsupported")
        return capture(equations, finish, changes=changes)

    def record(equations, finish, **kwargs):
        if kwargs.get("momentum") is not None:
            private.extend(weakref.ref(eq) for eq, _ in equations[:3])
        else:
            assert all(ref() is None for ref in private)
        attempts.append(len({eq.A.data.ptr for eq, _ in equations[:3]}))
        return prepare(equations, finish, **kwargs)

    monkeypatch.setattr(gpu_loop, "can_overlap", lambda n: failure != "budget")
    monkeypatch.setattr(gpu._cp, "empty", allocate)
    monkeypatch.setattr(gpu_loop, "DeviceLoop", reject)
    monkeypatch.setattr(gpu_loop, "prepare", record)
    _assert_equal(_solve(case, gpu_fv3d.CoupledSession()), reference)
    assert len(allocations) == (0 if failure == "budget" else 2)
    assert attempts == ([3, 1] if failure == "capture" else [1])


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_pressure_loop_skips_zero_and_resets_for_the_next_matrix(dtype):
    """The loop guards the whole V-cycle on a fresh initial residual."""
    try:
        gpu_loop._runtime()
    except (ImportError, OSError, AttributeError, NotImplementedError):
        pytest.skip("requires the matching CUDA graph runtime")
    cp = gpu._cp
    shape = (9, 9, 9)
    plan = gpu.LinearPlan.on(cp.empty((18, 9**3), dtype), shape, symmetric=True,
                             jacobi=False, rtol=0., maxiter=2)
    output = cp.empty_like(plan.x)
    loop = gpu_loop.DeviceLoop([(plan, lambda: plan.x.fill(0))],
                               lambda: cp.copyto(output, plan.x))
    for system in ("zero", "identity", "breakdown", "capped", "zero"):
        plan.A.fill(0)
        plan.A[0].fill(0 if system == "breakdown" else 1.)
        plan.b.fill(0 if system == "zero" else 1.)
        if system == "capped":
            plan.A[1, 1:, :, :] = 0.4
            plan.A[2, :-1, :, :] = 0.4
        plan.ph.fill(42.)
        loop.launch()
        actual, residual, status = output.get(), plan.r.get(), plan._state.get()
        if system == "zero":
            assert status[0] == status[2] == 0
            assert np.all(plan.ph.get() == 42.)
        elif system == "capped":
            assert status[0] < 0 and status[2] == plan.maxiter
        else:
            assert status[0] == status[2] == 1
        plan.x.fill(0)
        assert plan.solve() == status[2]
        np.testing.assert_array_equal(actual.view("u1"), plan.x.get().view("u1"))
        np.testing.assert_array_equal(residual.view("u1"), plan.r.get().view("u1"))
