"""Air velocity overlays in board coordinates, without an OpenGL context."""
from types import SimpleNamespace

import numpy as np
import pytest

from fyta.viewer.airflow import GRID, FlowStyle, sample


def field(v):
    return SimpleNamespace(velocity_at=lambda pts: np.broadcast_to(v, pts.shape))


def draw(air, mode="Streamlines", plane="level", flat=False, **options):
    return sample(air, (0, 0, 0), (24, 16, 8), plane, 4., (2., 2., 2.),
                  FlowStyle(mode=mode, **options), flat)


@pytest.mark.parametrize(("plane", "axis"), [("level", 2), ("along_x", 1), ("along_y", 0),
                                              ("volume", None)])
def test_streamline_velocity_projection_and_arc(plane, axis):
    velocity = np.array([2., -3., 1.])
    data = draw(field(velocity), plane=plane)
    assert data.xyz.shape[0] > 0 and np.isfinite(data.xyz).all()
    if axis is not None:
        assert np.allclose(data.xyz[:, axis], 4.)
        velocity[axis] = 0.
    assert data.fastest == pytest.approx(np.linalg.norm(velocity))
    direction = data.xyz[1::2] - data.xyz[::2]
    np.testing.assert_allclose(np.cross(direction, velocity), 0., atol=1e-8)
    assert (direction @ velocity > 0.).all()
    assert (data.xyz >= -1e-8).all() and (data.xyz <= np.array([24, 16, 8]) + 1e-8).all()
    span = data.arc[1::2] - data.arc[::2]
    assert (span > 0.).all() and (span <= 1.000001).all()


@pytest.mark.parametrize("mode", ["Adaptive", "Streamlines"])
def test_no_arrow_or_path_can_skip_a_thin_solid_in_a_nested_grid(mode):
    wall = 9.61

    def air_at(pts):
        v = np.zeros_like(pts)
        v[:, 0] = 1.
        v[(pts[:, 0] > wall) & (pts[:, 0] < wall + .001)] = np.nan
        return v

    fine = SimpleNamespace(xf=np.array([8., wall, wall+.001, 11.]),
                           yf=np.array([0., 16.]), zf=np.array([0., 8.]))
    outer = SimpleNamespace(xf=np.arange(0., 25., 2.), yf=fine.yf, zf=fine.zf)
    air = SimpleNamespace(grid=fine, nested=SimpleNamespace(outer=outer), outer_result=True,
                          velocity_at=air_at)
    data = draw(air, mode, flat=True)
    assert np.all(data.xyz[:, 2] == 0.)
    if data.delta is not None:
        a, b = data.xyz, data.xyz + data.delta
    else:
        a, b = data.xyz[::2], data.xyz[1::2]
    assert np.any(a[:, 0] < wall) and np.any(a[:, 0] > wall)
    assert not np.any((a[:, 0] < wall) & (b[:, 0] > wall + .001))
    assert (a[:, 0] < b[:, 0]).all()


def test_adaptive_prioritises_faster_air_and_retains_weak_flow():
    def velocity(pts):
        v = np.zeros_like(pts)
        v[:, 0] = np.where(pts[:, 1] < 8., 4., .2)
        return v

    air = SimpleNamespace(velocity_at=velocity)
    data = draw(air, "Adaptive")
    np.testing.assert_array_equal(data.xyz, draw(air, "Adaptive").xyz)
    fast = data.xyz[:, 1] < 8.
    assert fast.sum() > 2 * (~fast).sum() > 0
    assert np.all(draw(air, "Adaptive", minimum=8).xyz[:, 1] < 8.)
    assert len(draw(air, "Adaptive", density=12).xyz) < len(data.xyz)
    half = draw(air, "Adaptive", size=50)
    assert np.median(half.delta[:, 0]) < np.median(data.delta[:, 0])
    for mode in ("Grid", "Adaptive", "Streamlines"):
        assert draw(field([0., 0., 1.]), mode, flat=True) is None
        assert draw(field([np.nan, 0., 0.]), mode) is None
        assert draw(field([1., 0., 2.]), mode, flat=True).fastest == 1.


@pytest.mark.parametrize("mode", ["Adaptive", "Streamlines"])
@pytest.mark.parametrize("plane", ["level", "along_x", "along_y", "volume"])
def test_finer_axis_spacing_adds_detail_in_large_air_regions(mode, plane):
    air = field([1., .4, .2])
    style = FlowStyle(mode=mode, density=21)

    def count(spacing):
        data = sample(air, (0, 0, 0), (260, 250, 100), plane, 5., (spacing,) * 3,
                      style, flat=plane == "level")
        if data.arc is None:
            return len(data.xyz)
        # Each unit of arc carries one arrowhead, regardless of path subdivision.
        return round((data.arc[1::2] - data.arc[::2]).sum())

    assert count(5.) < count(2.)


@pytest.mark.parametrize("mode", ["Adaptive", "Streamlines"])
def test_density_still_increases_above_default_in_a_large_volume(mode):
    air = field([1., 0., 0.])

    def count(density):
        style = FlowStyle(mode=mode, density=density)
        data = sample(air, (0, 0, 0), (300, 150, 100), "volume", 0, (5., 5., 5.), style, False)
        return len(data.xyz) if data.arc is None else np.count_nonzero(data.arc == 0)

    assert count(30) < count(120) < count(300)


def test_grid_spacing_and_saved_airflow_controls():
    grid = draw(field([2., 0., 0.]), "Grid", density=60, length="Proportional")
    assert grid.spacing == (1., 1.)
    np.testing.assert_allclose(grid.delta[:, 0], .95)
    assert FlowStyle.load({"density": -3, "size": 500, "mode": "unknown", "animate": "no",
                           "colour": True, "length": [], "minimum": None}) == FlowStyle(
                               density=5, size=160)
    assert FlowStyle.load(vars(GRID)) == GRID
