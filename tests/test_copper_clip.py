"""Copper only: the field cut to the exact copper on a coverage mesh."""
import numpy as np
import shapely
import triangle

from fyta.thermal.mesh import coverage
from fyta.viewer.copper_clip import clip_field


def test_clip_field_follows_the_copper_exactly():
    t = triangle.triangulate({"vertices": np.array([[0, 0], [40, 0], [40, 25], [0, 25]],
                                                   float)}, "qa0.5")
    xy, tris = t["vertices"], t["triangles"].astype(np.int64)
    polys = shapely.polygons(xy[tris])
    traces = [shapely.LineString([(2, 2 + 2.1 * i), (38, 6 + 1.7 * i)]).buffer(0.3)
              for i in range(6)]
    pour = shapely.box(5, 18, 35, 24).difference(
        shapely.MultiPoint([(7 + 2.5 * i, 21) for i in range(11)]).buffer(0.5))
    cu = shapely.union_all([*traces, pour])
    share = coverage(polys, np.abs(shapely.area(polys)), cu)
    cf = clip_field(xy, tris, share, cu)
    p = cf.xy.reshape(-1, 3, 2)
    area = 0.5 * np.abs((p[:, 1, 0] - p[:, 0, 0]) * (p[:, 2, 1] - p[:, 0, 1])
                        - (p[:, 2, 0] - p[:, 0, 0]) * (p[:, 1, 1] - p[:, 0, 1]))
    assert abs(area.sum() - cu.area) < 1e-6 * cu.area
    # Every piece lies on the copper.
    c = p.mean(axis=1)
    assert shapely.contains_xy(cu.buffer(1e-6), c[:, 0], c[:, 1]).all()
    # A linear field reads the same on the pieces as on the mesh.
    f = 3.0 * xy[:, 0] - xy[:, 1]
    assert np.allclose(cf.values(f), 3.0 * cf.xy[:, 0] - cf.xy[:, 1])
