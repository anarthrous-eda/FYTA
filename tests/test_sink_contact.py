"""Conduction through the cells that touch a heatsink base."""
import numpy as np
import pytest

from fyta.cfd.coupling import _sink_cells, build_air_case
from fyta.cfd.mesh import Grid3D
from fyta.cfd.region import AirRegion
from fyta.settings import ThermalSettings


@pytest.mark.parametrize("bottom", [True, False])
@pytest.mark.parametrize("nz", [1, 9])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_sink_cells_match_full_grid_contact_and_heat(bottom, nz, dtype):
    rng = np.random.default_rng(2026)
    shape = (37, 16, nz)
    x, y, z = (np.cumsum(rng.uniform(0.001, 2.0, n + 1)) for n in shape)
    owners = rng.integers(-1, 4, size=shape, dtype=np.int32)
    grid = Grid3D(x.astype(dtype), y.astype(dtype), z, owners.copy(), [])
    case = build_air_case(grid, AirRegion((10.0,) * 6), ThermalSettings(),
                          ambient_c=25.0, wall_c=None)
    conductivity = case.k.copy()
    volumes = np.einsum("i,j,k->ijk", np.diff(grid.xf), np.diff(grid.yf), np.diff(grid.zf))
    field = rng.standard_normal(shape)[:, ::-1]
    field[::7] = -0.0
    q = np.zeros(shape)
    for sink in (1, 2, 7):
        indices, weights = _sink_cells(grid, case, sink, 170.0 + sink, bottom)
        neighbour = np.roll(owners, -1 if bottom else 1, axis=2)
        neighbour[:, :, -1 if bottom else 0] = -1
        contact = (owners == sink) & (neighbour >= 0) & (neighbour != sink)
        conductivity[owners == sink] = 170.0 + sink
        np.testing.assert_array_equal(grid.owner, owners)
        np.testing.assert_array_equal(case.k, conductivity)
        np.testing.assert_array_equal(indices, np.flatnonzero(contact))
        assert weights.tobytes() == volumes[contact].tobytes()
        if not len(indices):
            assert nz == 1 or sink == 7
            continue
        case.q.flat[indices] = 7.5 / (float(weights.sum()) * 1e-9)
        q[contact] = 7.5 / (float(volumes[contact].sum()) * 1e-9)
        assert case.q.tobytes() == q.tobytes()
        assert ((field.flat[indices] * weights).tobytes()
                == (field[contact] * volumes[contact]).tobytes())
        assert (case.q.flat[indices] * weights * 1e-9).sum() == pytest.approx(7.5)
