"""Private solved-air snapshots keep an independent copy for retries."""
from __future__ import annotations

import pickle

import numpy as np
import pytest

from fyta.cfd import fv3d, gpu
from fyta.cfd.gpu_fv3d import CoupledSession
from tests.test_cfd_precision_gpu import _cube

pytestmark = pytest.mark.skipif(not gpu.available(), reason="requires CUDA")
FIELDS = ("u", "v", "w", "p", "T", "mu_t", "k_eff")


def _bytes(result):
    return [None if a is None else a.tobytes() for a in (getattr(result, k) for k in FIELDS)]


def test_two_buffers_hold_distinct_answers_and_preserve_float_bits():
    cp = gpu._cp
    session = CoupledSession(pin_snapshots=True)
    values = np.array([[1.5, np.nan, -0.0, np.inf], [2.5, 0.0, -np.inf, 2.0]])
    values.view(np.uint64)[0, 1] = 0x7FF8000000001234
    with cp.cuda.Stream(non_blocking=True):
        fields = (cp.asarray(values), cp.asarray(values[:, :1]), None)
        first = session.snapshot(fields)
        assert first is not None and first[2] is None
        fields[0].fill(10.0)
        second = session.snapshot(fields)
        assert second is not None
        assert first[0].tobytes() == values.tobytes()
        assert first[1].tobytes() == values[:, :1].tobytes()
        assert not np.shares_memory(first[0], first[1])
        assert not np.shares_memory(first[0], second[0])
        assert session.snapshot(fields) is None
        del first
        fields[0].fill(12.5)
        third = session.snapshot(fields)
        assert third is not None and session._buffers == 2
    session.clear()
    assert session._pool is None
    np.testing.assert_array_equal(second[0], 10.0)
    np.testing.assert_array_equal(third[0], 12.5)


def test_allocation_failure_and_oversized_fields_keep_ordinary_downloads(monkeypatch):
    cp = gpu._cp
    session = CoupledSession(pin_snapshots=True)
    large = np.broadcast_to(0.0, 5_000_000)
    assert session.snapshot([large]) is None and session._pool is None

    def fail():
        raise MemoryError

    case = _cube(n=7)
    expected = fv3d.solve(case, device="gpu", max_iter=4)
    monkeypatch.setattr(cp.cuda, "PinnedMemoryPool", fail)
    got = fv3d.solve(case, device="gpu", max_iter=4, _card=session)
    assert _bytes(got) == _bytes(expected)
    assert not session.pin_snapshots
    session.finish(got)
    assert got.T.flags.owndata


@pytest.mark.parametrize("variable", [False, True])
def test_cancel_and_retry_have_a_complete_state_and_final_result_owns_arrays(variable):
    session = CoupledSession(pin_snapshots=True)
    case = _cube(n=9)
    case.solid[2:4, 2:6, :2] = True
    case.tfix[case.solid] = 1.2

    def run(initial=None, card=session, cancel=None):
        return fv3d.solve(case, init=initial, _card=card, should_stop=cancel,
                          device="gpu", max_iter=4, variable_properties=variable)

    first = run()
    initial = _bytes(first)
    assert not first.T.flags.owndata

    def stop():
        raise RuntimeError("Stop")

    with pytest.raises(RuntimeError, match="Stop"):
        run(first, cancel=stop)
    assert session.previous is None
    case.q[3, 4, 0] = 8.0
    case.tfix[3, 4, 0] = np.nan
    previous = run(first)
    case.tfix[3, 4, 0] = -0.0
    case.sides[5].t_fixed[1:4, 1:4] = True
    case.sides[5].t[1:4, 1:4] = 1.5
    expected = run(previous, card=None)
    got = run(previous)
    session.finish(got)
    assert session.previous is session.advance is session._pool is None
    assert _bytes(first) == initial
    assert _bytes(got) == _bytes(expected)
    assert _bytes(pickle.loads(pickle.dumps(got))) == _bytes(got)
    assert got.history == expected.history
    for key in FIELDS:
        data = getattr(got, key)
        assert data is None or data.flags.owndata
