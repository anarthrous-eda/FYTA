"""Where the model's solids touch, or nearly touch, the board, the parts and
each other.

Each solid's **flat faces** (triangles square to an axis, by their outward
normals, grouped by the plane they lie in) are matched with the faces of
the others that face them: a face looking up the axis at ``c_lower`` and
one looking down it at ``c_upper``, ``0 <= c_upper - c_lower <=``
:data:`MAX_GAP_MM`, overlapping in plan by at least :data:`MIN_AREA_MM2`.
The board offers its top face (z = 0, looking up) and bottom face (looking
down) over its outline; a part's body its top (looking away from the
board) over its outline. A pair is dropped when something else (another
solid, the board, a body) stands between the two faces over most of the
overlap: a gap pad between a lid and a chip gives lid - pad and pad - chip,
not lid - chip.

Contacts are found again every run from the geometry, so moving the model
or changing a role is followed; the user's choices on them (on / off, an
interface) are kept by the pair's key (:mod:`fyta.chassis.setup`).

**Conductance** (:func:`conductance`): ``A / (R''_joint + R''_a + R''_b)``.
The joint: the interface the user gave; else across a gap, still air and
radiation (:func:`fyta.thermal.convection.gap_h`, as under a part); else a
dry joint (:data:`fyta.chassis.setup.DEFAULT_JOINT_K_CM2_W`). Each solid of
one temperature adds half its own thickness at the contact over its
conductivity (a gap pad's resistance is its thickness over k; a lid's
pedestal is a column of metal); conducting solids carry their own.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import shapely
from shapely.geometry.base import BaseGeometry

from fyta.chassis.model import PLANE_AXES, ModelPart
from fyta.chassis.setup import DEFAULT_JOINT_K_CM2_W, contact_key

MAX_GAP_MM = 2.0
MIN_AREA_MM2 = 0.5
#: A face counts as square to an axis when its normal is this close to it.
_SQUARE = 0.999
_PLANE_MM = 1e-3
BOARD_TOP = "board:top"
BOARD_BOTTOM = "board:bottom"


def body_id(designator: str) -> str:
    return f"part:{designator}"


@dataclass
class Face:
    axis: int
    sign: int          # +1: looks up the axis
    c: float
    poly: BaseGeometry


@dataclass
class Contact:
    lower: str
    upper: str
    axis: int
    c_lower: float
    c_upper: float
    region: BaseGeometry
    #: Contact areas at the same gap are joined.
    area_mm2: float = 0.0

    @property
    def gap_mm(self) -> float:
        return max(self.c_upper - self.c_lower, 0.0)

    @property
    def key(self) -> str:
        return contact_key(self.lower, self.upper)

    def other(self, me: str) -> str:
        return self.upper if me == self.lower else self.lower

    def describe(self) -> str:
        gap = "touching" if self.gap_mm < 0.01 else f"{self.gap_mm:.2f} mm apart"
        return f"{self.lower} – {self.upper}: {self.area_mm2:.0f} mm², {gap}"


def flat_faces(part: ModelPart) -> list[Face]:
    n = part.normals
    out: list[Face] = []
    for axis in range(3):
        u, v = PLANE_AXES[axis]
        for sgn in (1, -1):
            sel = np.nonzero(n[:, axis] * sgn > _SQUARE)[0]
            if not len(sel):
                continue
            t = part.tris[sel]
            c = np.round(t[:, :, axis].mean(axis=1) / _PLANE_MM) * _PLANE_MM
            for cv in np.unique(c):
                tt = t[c == cv][:, :, [u, v]]
                a = 0.5 * ((tt[:, 1, 0] - tt[:, 0, 0]) * (tt[:, 2, 1] - tt[:, 0, 1])
                           - (tt[:, 2, 0] - tt[:, 0, 0]) * (tt[:, 1, 1] - tt[:, 0, 1]))
                tt = tt[np.abs(a) > 1e-9]
                if not len(tt):
                    continue
                poly = shapely.union_all([shapely.Polygon(q) for q in tt])
                out.append(Face(axis, sgn, float(cv), poly))
    return out


@dataclass
class Target:
    """Something a solid can touch that is not one: the board's faces, a
    part's body. ``extent``: its span along z, for the in-between test."""
    id: str
    faces: list[Face]
    extent: tuple[float, float]
    plan: BaseGeometry


def board_targets(outline: BaseGeometry, thickness: float) -> list[Target]:
    return [Target(BOARD_TOP, [Face(2, 1, 0.0, outline)], (-thickness, 0.0), outline),
            Target(BOARD_BOTTOM, [Face(2, -1, -thickness, outline)], (-thickness, 0.0),
                   outline)]


def body_targets(bodies: dict, thickness: float) -> list[Target]:
    out = []
    for des, b in bodies.items():
        if b.outline is None or b.outline.is_empty:
            continue
        if getattr(b, "bottom", False):
            c = -thickness - b.z_top_mm
            out.append(Target(body_id(des), [Face(2, -1, c, b.outline)],
                              (c, -thickness), b.outline))
        else:
            out.append(Target(body_id(des), [Face(2, 1, b.z_top_mm, b.outline)],
                              (0.0, b.z_top_mm), b.outline))
    return out


@dataclass
class _Thing:
    id: str
    faces: list[Face]
    lo: np.ndarray
    hi: np.ndarray
    outlines: dict[int, BaseGeometry] = field(default_factory=dict)
    part: ModelPart | None = None

    def outline(self, axis: int) -> BaseGeometry:
        if axis not in self.outlines:
            self.outlines[axis] = (self.part.outline(axis) if self.part is not None
                                   else shapely.Polygon())
        return self.outlines[axis]


def find_contacts(solids: dict[str, ModelPart], targets: list[Target],
                  max_gap_mm: float = MAX_GAP_MM) -> list[Contact]:
    """Every contact between *solids* (in the board's frame) and between
    them and *targets* (see the module doc)."""
    things: list[_Thing] = []
    for pid, p in solids.items():
        lo, hi = p.bounds
        things.append(_Thing(pid, flat_faces(p), lo, hi, part=p))
    for t in targets:
        lo = np.array([*t.plan.bounds[:2], t.extent[0]])
        hi = np.array([*t.plan.bounds[2:], t.extent[1]])
        things.append(_Thing(t.id, t.faces, lo, hi, outlines={2: t.plan}))
    is_solid = {t.id: t.part is not None for t in things}
    found: dict[tuple[str, str], Contact] = {}
    for i, a in enumerate(things):
        for b in things[i + 1:]:
            if not (is_solid[a.id] or is_solid[b.id]):
                continue
            # Bounding boxes within the gap of each other.
            if np.any(a.lo - max_gap_mm > b.hi) or np.any(b.lo - max_gap_mm > a.hi):
                continue
            for low, up in ((a, b), (b, a)):
                for fl in low.faces:
                    if fl.sign != 1:
                        continue
                    for fu in up.faces:
                        if fu.sign != -1 or fu.axis != fl.axis:
                            continue
                        gap = fu.c - fl.c
                        if gap < -_PLANE_MM or gap > max_gap_mm:
                            continue
                        reg = fl.poly.intersection(fu.poly)
                        if reg.is_empty or reg.area < MIN_AREA_MM2:
                            continue
                        if gap > _PLANE_MM and _blocked(things, low.id, up.id, fl.axis,
                                                        fl.c, fu.c, reg):
                            continue
                        key = (low.id, up.id)
                        cur = found.get(key)
                        if cur is None or gap < cur.gap_mm - _PLANE_MM:
                            found[key] = Contact(low.id, up.id, fl.axis, fl.c, fu.c, reg,
                                                 reg.area)
                        elif abs(gap - cur.gap_mm) <= _PLANE_MM and cur.axis == fl.axis:
                            cur.region = cur.region.union(reg)
                            cur.area_mm2 = cur.region.area
    return sorted(found.values(), key=lambda c: (c.upper, c.lower))


def _blocked(things: list[_Thing], a: str, b: str, axis: int, c0: float, c1: float,
             reg: BaseGeometry) -> bool:
    """Something else between the faces at the overlap's middle: its own
    material (a ray through it) between ``c0`` and ``c1``, not just its
    bounding box (a tray around the board is hollow there)."""
    pt = reg.representative_point()
    u, v = PLANE_AXES[axis]
    for t in things:
        if t.id in (a, b):
            continue
        if t.hi[axis] <= c0 + _PLANE_MM or t.lo[axis] >= c1 - _PLANE_MM:
            continue
        if not (t.lo[u] <= pt.x <= t.hi[u] and t.lo[v] <= pt.y <= t.hi[v]):
            continue
        if t.part is None:
            ol = t.outline(axis)
            if not ol.is_empty and ol.contains(pt):
                return True
            continue
        for z0, z1 in _runs(t.part, axis, (pt.x, pt.y)):
            if z1 > c0 + _PLANE_MM and z0 < c1 - _PLANE_MM:
                return True
    return False


def _runs(part: ModelPart, axis: int, point_uv: tuple[float, float]
          ) -> list[tuple[float, float]]:
    """The runs of solid a line along *axis* through the plan point cuts."""
    u, v = PLANE_AXES[axis]
    t = part.tris
    p = t[:, :, [u, v]]
    e1, e2 = p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]
    det = e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]
    ok = np.abs(det) > 1e-12
    q = np.asarray(point_uv) + np.array([1.37e-5, 2.91e-5])
    d = q - p[:, 0]
    with np.errstate(divide="ignore", invalid="ignore"):
        a = (d[:, 0] * e2[:, 1] - d[:, 1] * e2[:, 0]) / det
        b = (e1[:, 0] * d[:, 1] - e1[:, 1] * d[:, 0]) / det
        hit = ok & (a >= 0) & (b >= 0) & (a + b <= 1)
    if not hit.any():
        return []
    z = t[hit, 0, axis] + a[hit] * (t[hit, 1, axis] - t[hit, 0, axis]) \
        + b[hit] * (t[hit, 2, axis] - t[hit, 0, axis])
    z = np.sort(z)
    return [(float(z[i]), float(z[i + 1])) for i in range(0, len(z) - 1, 2)]


def thickness_at(part: ModelPart, axis: int, point_uv: tuple[float, float],
                 c_face: float) -> float:
    """How far the solid goes on from its face at *c_face*, along *axis*,
    at the plan point: the run of solid that starts (or ends) there."""
    u, v = PLANE_AXES[axis]
    t = part.tris
    p = t[:, :, [u, v]]
    e1, e2 = p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]
    det = e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]
    ok = np.abs(det) > 1e-12
    d = np.asarray(point_uv) - p[:, 0]
    with np.errstate(divide="ignore", invalid="ignore"):
        a = (d[:, 0] * e2[:, 1] - d[:, 1] * e2[:, 0]) / det
        b = (e1[:, 0] * d[:, 1] - e1[:, 1] * d[:, 0]) / det
        hit = ok & (a >= -1e-9) & (b >= -1e-9) & (a + b <= 1 + 1e-9)
    if not hit.any():
        lo, hi = part.bounds
        return float(hi[axis] - lo[axis])
    z = t[hit, 0, axis] + a[hit] * (t[hit, 1, axis] - t[hit, 0, axis]) \
        + b[hit] * (t[hit, 2, axis] - t[hit, 0, axis])
    z = np.unique(np.round(z, 4))
    k = int(np.argmin(np.abs(z - c_face)))
    if k + 1 < len(z) and (k == 0 or k % 2 == 0):
        return float(z[k + 1] - z[k])
    if k > 0:
        return float(z[k] - z[k - 1])
    lo, hi = part.bounds
    return float(hi[axis] - lo[axis])


def joint_r_m2k_w(gap_mm: float, r_k_cm2_w: float | None, t_mean_c: float = 45.0,
                  eps_a: float = 0.9, eps_b: float = 0.9) -> float:
    """The joint's area resistance (m^2 K / W): see the module doc."""
    if r_k_cm2_w is not None:
        return max(r_k_cm2_w, 0.0) * 1e-4
    if gap_mm > 0.01:
        from fyta.thermal.convection import gap_h
        return 1.0 / max(gap_h(gap_mm * 1e-3, t_mean_c, eps_a, eps_b), 1e-9)
    return DEFAULT_JOINT_K_CM2_W * 1e-4
