"""Edited solved-air grids keep the previous staggered fields exactly."""
import numpy as np
import pytest
from scipy.interpolate import RegularGridInterpolator

from fyta.cfd import fv3d
from fyta.cfd.coupling import AirSolution, start_from
from fyta.cfd.mesh import Grid3D
from fyta.cfd.region import AirRegion

FLOW = ((0.0, 0.0, -1.0), None, None, "laminar")


def _case(x, y, z):
    lengths = [len(a) - 1 for a in (x, y, z)]
    sides = []
    for axis in range(3):
        shape = tuple(n for i, n in enumerate(lengths) if i != axis)
        sides.extend(fv3d.Side3D.uniform(shape, fv3d.WALL) for _ in range(2))
    return fv3d.Case3D(x, y, z, fv3d.Fluid.air(25.0), sides)


def _axes(case, stagger):
    faces = (case.xf, case.yf, case.zf)
    return [faces[i] if i == stagger else c for i, c in enumerate(case.centres())]


def _solution(case, result):
    grid = Grid3D(case.xf, case.yf, case.zf, case.zone, [])
    return AirSolution(grid, AirRegion((2.0,) * 6), case, result, 2, flow=FLOW)


def _previous(case, dtype):
    rng = np.random.default_rng(17)

    def field(stagger):
        shape = tuple(len(a) for a in _axes(case, stagger))
        data = rng.standard_normal(shape).astype(dtype)
        data[::2, :, :] = -0.0
        return data[:, ::-1, :]

    return fv3d.Result3D(case, field(0), field(1), field(2), field(None), field(None),
                         5, True, 0.0, [])


@pytest.mark.parametrize("geometry", ["resize", "move_x", "outer", "thin", "reverse", "slabs"])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_new_grid_matches_trilinear_interpolation_including_signed_zero(geometry, dtype):
    rng = np.random.default_rng(117)

    def coords(n):
        return np.cumsum(rng.uniform(1e-4, 5e-3, n)).astype(dtype)

    x, y, z = coords(8), coords(12), coords(2 if geometry == "thin" else 6)
    if geometry == "reverse":
        y = y[::-1]
    old = _case(x, y, z)
    if geometry == "slabs":
        new = _case(coords(101), coords(61), coords(17))
    elif geometry == "move_x":
        new = _case(x + 1e-4, y, z)
    else:
        new = _case(coords(12), coords(8), coords(11))
    source = _previous(old, dtype)
    outer = geometry == "outer"
    previous = _solution(old, source)
    if outer:
        previous = _solution(new, _previous(new, dtype))
        previous.outer_case, previous.outer_result = old, source
    got = start_from(previous, new, FLOW, 27.5, outer=outer)
    assert got is not None and got.case is new
    for name, stagger in zip(("u", "v", "w", "p", "T"), (0, 1, 2, None, None), strict=True):
        axes = _axes(old, stagger)
        points = _axes(new, stagger)
        points = [np.clip(p, a[0], a[-1]) for a, p in zip(axes, points, strict=True)]
        query = np.stack(np.meshgrid(*points, indexing="ij"), axis=-1)
        field = getattr(source, name)
        interp = RegularGridInterpolator(axes, field, bounds_error=False, fill_value=None)
        expected = interp(query)
        if name == "T":
            expected += 2.5
        actual = getattr(got, name)
        assert actual.dtype == expected.dtype and actual.flags.c_contiguous
        assert not np.shares_memory(actual, field)
        np.testing.assert_array_equal(actual.view(np.uint64), expected.view(np.uint64))


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_nonfinite_previous_air_is_never_interpolated(bad):
    axis = np.linspace(0, 0.1, 5)
    old, new = _case(axis, axis, axis), _case(axis, axis + 0.01, axis)
    source = _previous(old, float)
    source.w[0, 0, -1] = bad
    previous = _solution(old, source)
    assert start_from(previous, new, FLOW, 25.0) is None
