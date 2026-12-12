"""The air region (fyta.cfd.region) as drawn on the board view: its box's
edges and faces, one face's edges picked out, the gravity arrow, and which
wall of the box a point in the plan view is on (for dragging it in editor
mode). No Qt here.

Positions are the board's frame (mm): x and y as the design, z up from the
top face (the bottom face at -thickness). The board view maps z to its
drawn (pulled-apart) stack before drawing in 3D.
"""
from __future__ import annotations

import numpy as np

from fyta.cfd.region import SIDES

Vec3 = tuple[float, float, float]

#: The box's eight corners as (x, y, z) picks from (lo, hi): 0 lo, 1 hi.
_CORNERS = [(i, j, k) for k in (0, 1) for j in (0, 1) for i in (0, 1)]
#: Its twelve edges, as corner index pairs.
_EDGES = [(0, 1), (2, 3), (4, 5), (6, 7), (0, 2), (1, 3), (4, 6), (5, 7),
          (0, 4), (1, 5), (2, 6), (3, 7)]
#: Each side's face: the axis it is across and which end (0 lo, 1 hi).
_FACE = {"left": (0, 0), "right": (0, 1), "front": (1, 0), "back": (1, 1),
         "below": (2, 0), "above": (2, 1)}
#: The plan view's walls (the four that stand up from it).
PLAN_SIDES = ("left", "right", "front", "back")
#: Each plan wall's edge in :func:`plan_edges` (front, right, back, left).
PLAN_EDGE_ORDER = {"front": 0, "right": 1, "back": 2, "left": 3}


def _corners(lo: Vec3, hi: Vec3) -> np.ndarray:
    b = (lo, hi)
    return np.array([[b[i][0], b[j][1], b[k][2]] for i, j, k in _CORNERS], np.float64)


def box_edges(lo: Vec3, hi: Vec3) -> np.ndarray:
    """The box's twelve edges as GL_LINES vertex pairs (24, 3)."""
    c = _corners(lo, hi)
    return np.array([c[e] for pair in _EDGES for e in pair], np.float64)


def face_edges(lo: Vec3, hi: Vec3, side: str) -> np.ndarray:
    """The four edges of one face (8, 3)."""
    axis, end = _FACE[side]
    c = _corners(lo, hi)
    on = [n for n, ijk in enumerate(_CORNERS) if ijk[axis] == end]
    return np.array([c[e] for a, b in _EDGES if a in on and b in on for e in (a, b)],
                    np.float64)


def box_faces(lo: Vec3, hi: Vec3, sides=SIDES) -> np.ndarray:
    """Two triangles per face of *sides* (6k, 3)."""
    c = _corners(lo, hi)
    out = []
    for side in sides:
        axis, end = _FACE[side]
        on = [n for n, ijk in enumerate(_CORNERS) if ijk[axis] == end]
        # The four corners in order round the face: the two other axes'
        # (lo, lo), (hi, lo), (hi, hi), (lo, hi).
        u, v = [a for a in range(3) if a != axis]
        q = sorted(on, key=lambda n: (_CORNERS[n][v], _CORNERS[n][u]))
        a, b, d, e = q[0], q[1], q[3], q[2]
        out += [c[a], c[b], c[d], c[a], c[d], c[e]]
    return np.array(out, np.float64).reshape(-1, 3)


def face_centres(lo: Vec3, hi: Vec3) -> dict[str, Vec3]:
    """Each face's centre: where its 3D handle is drawn."""
    mid = [0.5 * (lo[a] + hi[a]) for a in range(3)]
    out: dict[str, Vec3] = {}
    for side in SIDES:
        axis, end = _FACE[side]
        p = list(mid)
        p[axis] = (lo, hi)[end][axis]
        out[side] = (p[0], p[1], p[2])
    return out


def axis_of(side: str) -> tuple[int, float]:
    """The axis a face moves along and the sign of its outward direction."""
    axis, end = _FACE[side]
    return axis, (1.0 if end else -1.0)


def slice_layer(zf: np.ndarray, z: float) -> int:
    """The grid's cell layer holding the height *z* (clamped)."""
    return int(np.clip(np.searchsorted(zf, z) - 1, 0, len(zf) - 2))


def slice_quads(xf: np.ndarray, yf: np.ndarray, z: float, values: np.ndarray,
                keep: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``(positions (6k, 3), value per vertex (6k,))``: two triangles per
    cell of a plan grid at height *z*, for the cells where *keep* (nx, ny);
    each carries its cell's value (flat shading, cell by cell)."""
    ii, jj = np.nonzero(keep)
    if not len(ii):
        return np.zeros((0, 3)), np.zeros(0)
    x0, x1 = xf[ii], xf[ii + 1]
    y0, y1 = yf[jj], yf[jj + 1]
    zz = np.full(len(ii), float(z))
    corners = [(x0, y0), (x1, y0), (x1, y1), (x0, y0), (x1, y1), (x0, y1)]
    pos = np.stack([np.stack([cx, cy, zz], axis=1) for cx, cy in corners], axis=1)
    vals = np.repeat(values[ii, jj], 6)
    return pos.reshape(-1, 3), vals


def plan_edges(lo: Vec3, hi: Vec3) -> np.ndarray:
    """The box seen from above: its four plan edges (8, 2)."""
    x0, y0, x1, y1 = lo[0], lo[1], hi[0], hi[1]
    return np.array([[x0, y0], [x1, y0], [x1, y0], [x1, y1], [x1, y1], [x0, y1],
                     [x0, y1], [x0, y0]], np.float64)


def plan_side_at(lo: Vec3, hi: Vec3, x: float, y: float, tol: float) -> str | None:
    """The plan wall (left, right, front or back) within *tol* of (x, y),
    the nearest one; None when none is."""
    x0, y0, x1, y1 = lo[0], lo[1], hi[0], hi[1]
    best, side = tol, None
    if y0 - tol <= y <= y1 + tol:
        for s, d in (("left", abs(x - x0)), ("right", abs(x - x1))):
            if d <= best:
                best, side = d, s
    if x0 - tol <= x <= x1 + tol:
        for s, d in (("front", abs(y - y0)), ("back", abs(y - y1))):
            if d <= best:
                best, side = d, s
    return side


def gravity_arrow(lo: Vec3, hi: Vec3, g: Vec3) -> np.ndarray:
    """An arrow along gravity *g* (a unit vector along an axis) just outside
    the box's +x side, a quarter of the box's extent along *g* long: the
    shaft and two barbs as GL_LINES pairs (6, 3)."""
    lo_a, hi_a = np.asarray(lo, float), np.asarray(hi, float)
    size = hi_a - lo_a
    gv = np.asarray(g, float)
    axis = int(np.argmax(np.abs(gv)))
    length = 0.25 * size[axis]
    mid = 0.5 * (lo_a + hi_a)
    start = mid.copy()
    start[0] = hi_a[0] + 0.08 * max(size[0], size[1])
    start[axis] = mid[axis] + 0.5 * length * (-np.sign(gv[axis]))
    tip = start + gv * length
    # Barbs in the plane of the arrow and x (or y, for an arrow along x).
    side = np.zeros(3)
    side[1 if axis == 0 else 0] = 1.0
    back = -gv * 0.3 * length
    barbs = [tip + back + 0.15 * length * side, tip + back - 0.15 * length * side]
    return np.array([start, tip, tip, barbs[0], tip, barbs[1]], np.float64)
