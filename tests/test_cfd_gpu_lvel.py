"""Fixed-grid LVEL must keep every wall-law test and air-only cap."""
from __future__ import annotations

import numpy as np
import pytest

from fyta.cfd import gpu, gpu_fv3d, turbulence
from tests.test_cfd_precision_gpu import _cube

pytestmark = pytest.mark.skipif(not gpu.available(), reason="requires CUDA")


@pytest.mark.parametrize("cap", [0.01, 0.004, None])
@pytest.mark.parametrize("mask", ["mixed", "all air", "all solid"])
def test_fixed_grid_lvel_matches_fresh_selections(cap, mask):
    cp = gpu._cp
    case = _cube(n=11)
    if mask == "mixed":
        case.solid[::2, 1::3, :5] = True
    if mask == "all solid":
        case.solid.fill(True)
    opts = turbulence.Lvel(cap=cap, cap_length=0.31, cap_l_plus=0.23)
    rng = np.random.default_rng(471)
    air = np.flatnonzero(~case.solid.ravel())
    solid = cp.asarray(case.solid)
    vol = cp.asarray(turbulence.cell_volumes(case))
    length = cp.asarray(np.where(case.solid, 0.0, rng.uniform(0.0, 0.4, case.shape)))
    distance = length + cp.asarray(rng.uniform(0.0, 0.7, case.shape))
    vel = [cp.empty(tuple(n + (i == a) for i, n in enumerate(case.shape))) for a in range(3)]
    eddy = gpu_fv3d._DeviceLvel(case, opts, length, distance, air, solid)
    replay = gpu.Replay()
    actual = cp.zeros_like(length)
    reference = cp.zeros_like(length)
    # Transition from rest to high-speed and back without changing addresses.
    for scale in (0.0, 4.0, 1e5, 0.15):
        for field in vel:
            field.set(scale * rng.normal(size=field.shape))
        speed = turbulence.cell_speed(*vel)
        limit = turbulence.cap_value(case.fluid, length, solid, vol, speed, opts)
        expected = turbulence.eddy_viscosity(case, length, *vel, D=distance,
                                             opts=opts, solid=solid, vol=vol)
        reference[:] = reference + 0.5 * (expected - reference)
        eddy.update(replay, vel, actual)
        if eddy.cap is not None:
            assert float(eddy.limit) == limit
        else:
            assert limit is None
        np.testing.assert_array_equal(actual.get(), reference.get())
