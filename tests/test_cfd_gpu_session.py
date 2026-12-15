"""Refresh a coupled air grid in place, including retries and moving walls."""
from __future__ import annotations

import numpy as np
import pytest

from fyta.cfd import fv3d, gpu, gpu_fv3d, turbulence
from tests.test_cfd_precision_gpu import _cube

pytestmark = pytest.mark.skipif(not gpu.available(), reason="requires CUDA")


def _compare(a, b):
    assert (a.iterations, a.converged) == (b.iterations, b.converged)
    for key in ("u", "v", "w", "p", "T", "history", "mu_t", "k_eff"):
        x, y = getattr(a, key), getattr(b, key)
        if x is None:
            assert y is None
        else:
            np.testing.assert_array_equal(x, y, err_msg=key)


@pytest.mark.parametrize(("precision", "turb"), [("single", "laminar"), ("double", "lvel")])
def test_changed_boundaries_and_retries_match_fresh_solves(monkeypatch, precision, turb):
    case = _cube(n=10)
    case.solid[2:4, 3:5, :2] = True
    case.tfix[case.solid] = 1.2
    session = gpu_fv3d.CoupledSession()
    original = gpu_fv3d._prepare
    preparations = []

    def count(*args, **kw):
        preparations.append(1)
        return original(*args, **kw)

    monkeypatch.setattr(gpu_fv3d, "_prepare", count)
    opts = turbulence.FixedWalls()
    expected = actual = None
    for step in range(5):
        # The stack wall and the board change each exchange. A heat
        # source represents the input into a conducting sink.
        case.sides[5].t_fixed[2:6, 2:6] = True
        case.sides[5].t[2:6, 2:6] = 2.0 - step * 0.1
        case.q[4, 5, 6] = 2.0 + step
        case.tfix[case.solid] += 0.05
        if step == 4:  # a rejected warm start, retried from rest
            actual = expected = None
        options = {"precision": precision, "turbulence": turb, "lvel": opts, "device": "gpu",
                   "alpha_u": 0.7 if step < 3 else 0.42, "variable_properties": True, "max_iter": 6}
        expected = fv3d.solve(case, init=expected, **options)
        preparations.clear()
        actual = fv3d.solve(case, init=actual, _card=session, **options)
        assert len(preparations) == int(step in (0, 3, 4))
        _compare(actual, expected)
    session.clear()
    assert session.previous is None and session.advance is None


def test_failed_step_does_not_seed_the_next_exchange():
    case = _cube(n=9)
    session = gpu_fv3d.CoupledSession()
    start = fv3d.solve(case, max_iter=3, device="gpu", _card=session)

    def cancel():
        raise RuntimeError("cancelled from test")

    with pytest.raises(RuntimeError, match="cancelled from test"):
        fv3d.solve(case, max_iter=3, device="gpu", _card=session, init=start, should_stop=cancel)
    assert session.previous is None
    actual = fv3d.solve(case, max_iter=5, device="gpu", _card=session, init=start)
    expected = fv3d.solve(case, max_iter=5, device="gpu", init=start)
    _compare(actual, expected)
