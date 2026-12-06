"""Finding the design's own board in a 3D model, and the parts standing on it.

**The board** (:func:`find_board`): a part is a candidate when it is a plate
lying square to one of the file's axes (its extent along that axis within
:data:`THICKNESS_TOL_MM` or :data:`THICKNESS_TOL_REL` of the stackup's
thickness, and its other two extents at least
:data:`MIN_ASPECT` times that). Its outline seen along that axis is
compared with the board's outline (both filled, holes ignored) turned by a
quarter turn at a time, and by the angle between the two outlines' smallest
enclosing rectangles, and flipped (the board upside down), each centred on
the other: the score is the overlap's share of the union (intersection
over union). The best orientation of each candidate is kept, best first;
:data:`DETECTED_SCORE` or more counts as found. A board whose outline looks
the same turned or flipped (a plain rectangle) has several equal
orientations: :attr:`BoardMatch.ties` keeps them, and
:func:`choose_orientation` picks the one that puts the most of the
design's parts under parts of the model.

**Its parts** (:func:`match_parts`): every other part whose bounding box,
in the board's frame, stands on the top face (its bottom within
:data:`SEAT_TOL_MM` of z = 0) or hangs under the bottom face, inside the
outline, is paired with the design's part on that side whose body outline
it overlaps most (at least :data:`MIN_PART_IOU` of the union), by name
first when its name is a designator. Parts with no body in the design
(mounting holes) are not paired, so standoffs and screws stay.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import shapely
from shapely import affinity
from shapely.geometry.base import BaseGeometry

from fyta.chassis.model import PLANE_AXES, ModelFile, ModelPart

THICKNESS_TOL_MM = 0.25
THICKNESS_TOL_REL = 0.15
MIN_ASPECT = 5.0
DETECTED_SCORE = 0.97
#: Orientations within this of the best score are ties.
TIE_SCORE = 0.003
SEAT_TOL_MM = 1.0
MIN_PART_IOU = 0.3


@dataclass
class BoardMatch:
    part: str
    score: float
    #: Board frame -> file frame (4x4).
    to_assembly: np.ndarray
    flipped: bool
    thickness_mm: float
    axis: int
    #: Other orientations that score within :data:`TIE_SCORE` (4x4 each).
    ties: list[np.ndarray] = field(default_factory=list)

    @property
    def detected(self) -> bool:
        return self.score >= DETECTED_SCORE

    def describe(self) -> str:
        turn = _turn_deg(self.to_assembly, self.axis, self.flipped)
        side = "upside down" if self.flipped else "right way up"
        return (f"{self.part}: outline {self.score:.1%} the board's, "
                f"{self.thickness_mm:.2f} mm thick, {side}, turned {turn:g} deg")


def _turn_deg(m: np.ndarray, axis: int, flipped: bool) -> float:
    u, v = PLANE_AXES[axis]
    a = math.degrees(math.atan2(m[v, 0], m[u, 0]))
    return round(a % 360.0, 1) % 360.0


def board_outline(board) -> BaseGeometry:
    pts = [(p.x, p.y) for p in board.extract.board_outline]
    poly = shapely.Polygon(pts)
    if not poly.is_valid:
        poly = poly.buffer(0)
    return _filled(poly)


def _filled(g: BaseGeometry) -> BaseGeometry:
    parts = [shapely.Polygon(p.exterior) for p in shapely.get_parts(g)
             if isinstance(p, shapely.Polygon) and not p.is_empty]
    if not parts:
        return shapely.Polygon()
    return shapely.union_all(parts) if len(parts) > 1 else parts[0]


def _iou(a: BaseGeometry, b: BaseGeometry) -> float:
    u = a.union(b).area
    return a.intersection(b).area / u if u > 0 else 0.0


def _mrr_angle(g: BaseGeometry) -> float:
    r = g.minimum_rotated_rectangle
    c = list(r.exterior.coords)
    edges = [(c[i + 1][0] - c[i][0], c[i + 1][1] - c[i][1]) for i in range(2)]
    dx, dy = max(edges, key=lambda e: math.hypot(*e))
    return math.degrees(math.atan2(dy, dx))


def _plate_axis(part: ModelPart, thickness: float) -> int | None:
    lo, hi = part.bounds
    ext = hi - lo
    tol = max(THICKNESS_TOL_MM, THICKNESS_TOL_REL * thickness)
    best = None
    for a in range(3):
        others = [ext[k] for k in range(3) if k != a]
        if abs(ext[a] - thickness) <= tol and min(others) >= MIN_ASPECT * thickness:
            if best is None or abs(ext[a] - thickness) < abs(ext[best] - thickness):
                best = a
    return best


def _placement(axis: int, theta_deg: float, s: int, t_uv: tuple[float, float],
               n0: float) -> np.ndarray:
    """Board frame -> file frame: flip (s = -1: y, z negated), turn by
    *theta* about the plate's normal, move to (u, v) = t, n = n0 + s z."""
    c, si = math.cos(math.radians(theta_deg)), math.sin(math.radians(theta_deg))
    c, si = (float(round(x)) if abs(x - round(x)) < 1e-12 else x for x in (c, si))
    b3 = np.array([[c, -si * s, 0.0], [si, c * s, 0.0], [0.0, 0.0, float(s)]])
    u, v = PLANE_AXES[axis]
    perm = np.zeros((3, 3))
    perm[u, 0] = perm[v, 1] = perm[axis, 2] = 1.0
    m = np.eye(4)
    m[:3, :3] = perm @ b3
    m[:3, 3] = perm @ np.array([t_uv[0], t_uv[1], n0])
    return m


def find_board(model: ModelFile, outline: BaseGeometry, thickness: float,
               min_score: float = 0.5) -> list[BoardMatch]:
    """The parts that could be the board, best first (see the module doc)."""
    board = _filled(outline)
    if board.is_empty:
        return []
    b_angle = _mrr_angle(board)
    out: list[BoardMatch] = []
    for part in model.parts:
        axis = _plate_axis(part, thickness)
        if axis is None:
            continue
        plate = _filled(part.outline(axis))
        if plate.is_empty or plate.area <= 0:
            continue
        # A quick reject on size: the areas must be near.
        if not 0.6 < plate.area / board.area < 1.6:
            continue
        pc = plate.centroid
        p_angle = _mrr_angle(plate)
        angles = sorted({round((k * 90.0 + d) % 360.0, 6)
                         for k in range(4) for d in (0.0, p_angle - b_angle,
                                                     p_angle + b_angle)})
        scored: list[tuple[float, float, int]] = []
        for s in (1, -1):
            bm = affinity.scale(board, 1.0, float(s), origin=(0, 0))
            for th in angles:
                br = affinity.rotate(bm, th, origin=(0, 0))
                bc = br.centroid
                bt = affinity.translate(br, pc.x - bc.x, pc.y - bc.y)
                scored.append((_iou(bt, plate), th, s))
        scored.sort(key=lambda x: -x[0])
        best = scored[0][0]
        if best < min_score:
            continue
        lo, hi = part.bounds
        mats = []
        for sc, th, s in scored:
            if sc < best - TIE_SCORE:
                break
            # The translation: where the board's origin goes.
            bm = affinity.scale(board, 1.0, float(s), origin=(0, 0))
            br = affinity.rotate(bm, th, origin=(0, 0))
            bc = br.centroid
            n0 = float(hi[axis] if s == 1 else lo[axis])
            mats.append((_placement(axis, th, s, (pc.x - bc.x, pc.y - bc.y), n0), s))
        (m0, s0), rest = mats[0], mats[1:]
        out.append(BoardMatch(part.path, best, m0, s0 == -1, float(hi[axis] - lo[axis]),
                              axis, [m for m, _s in rest]))
    out.sort(key=lambda b: -b.score)
    return out


@dataclass
class DesignPart:
    """A part of the design as the matcher sees it: its body's outline in
    the board's frame and its side."""
    designator: str
    bottom: bool
    outline: BaseGeometry


def design_parts(board, bodies: dict | None = None) -> list[DesignPart]:
    """The design's parts with a body outline: from *bodies*
    (:func:`fyta.bodies.part_bodies`) when given, else the footprints'
    recorded bodies."""
    out = []
    if bodies:
        for des, b in bodies.items():
            if b.outline is not None and not b.outline.is_empty:
                out.append(DesignPart(des, bool(getattr(b, "bottom", False)), b.outline))
        return out
    x = board.extract
    comps = x.pcb_components
    for rec in x.component_bodies:
        if not rec.outline:
            continue
        c = comps[rec.component_index]
        poly = shapely.Polygon([(p.x, p.y) for p in rec.outline])
        if poly.is_valid and poly.area > 0:
            out.append(DesignPart(c.designator, str(c.layer_name).upper().startswith("B"),
                                  poly))
    return out


@dataclass
class PartMatches:
    #: Designator -> the model's part.
    paired: dict[str, str] = field(default_factory=dict)
    #: Parts standing on the board that match no part of the design.
    unpaired: list[str] = field(default_factory=list)


def match_parts(model: ModelFile, to_assembly: np.ndarray, thickness: float,
                outline: BaseGeometry, design: list[DesignPart],
                board_part: str | None = None) -> PartMatches:
    """Pair the model's parts on the board with the design's (module doc)."""
    inv = np.linalg.inv(np.asarray(to_assembly, dtype=np.float64))
    region = _filled(outline).buffer(1.0)
    by_name = {d.designator: d for d in design}
    cands: list[tuple[float, str, str]] = []
    out = PartMatches()
    on_board: list[str] = []
    for part in model.parts:
        if part.path == board_part:
            continue
        v = part.tris.reshape(-1, 3) @ inv[:3, :3].T + inv[:3, 3]
        lo, hi = v.min(axis=0), v.max(axis=0)
        top = -0.3 <= lo[2] <= SEAT_TOL_MM
        bottom = -thickness - SEAT_TOL_MM <= hi[2] <= -thickness + 0.3
        if not (top or bottom):
            continue
        box = shapely.box(lo[0], lo[1], hi[0], hi[1])
        if not region.contains(box.centroid):
            continue
        on_board.append(part.path)
        named = by_name.get(part.name)
        for d in design:
            if d.bottom != bottom:
                continue
            iou = _iou(box, d.outline.envelope)
            if iou >= MIN_PART_IOU:
                bonus = 1.0 if named is d else 0.0
                cands.append((iou + bonus, d.designator, part.path))
    used_d: set[str] = set()
    used_p: set[str] = set()
    for _score, des, path in sorted(cands, key=lambda c: -c[0]):
        if des in used_d or path in used_p:
            continue
        out.paired[des] = path
        used_d.add(des)
        used_p.add(path)
    out.unpaired = [p for p in on_board if p not in used_p]
    return out


def choose_orientation(model: ModelFile, match: BoardMatch, outline: BaseGeometry,
                       design: list[DesignPart]) -> tuple[np.ndarray, PartMatches]:
    """Of a match's equal orientations, the one pairing the most parts."""
    best = None
    for m in [match.to_assembly, *match.ties]:
        pm = match_parts(model, m, match.thickness_mm, outline, design, match.part)
        if best is None or len(pm.paired) > len(best[1].paired):
            best = (m, pm)
    assert best is not None
    return best
