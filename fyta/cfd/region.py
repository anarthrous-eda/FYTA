"""The air region: the box of air around the board that the solved air
fills, and the same box the correlations' enclosure is.

**One object.** With the board in an enclosure (Conditions: Enclosure) the
region is the air inside the box's walls; in open air it is how far round
the board the air is solved, its faces open to the room. The Enclosure's
length x width x height and the board's standoff are this region seen from
outside (:func:`sync_box`), so the correlations and the solved air see one
box.

**Placed by clearances, in the board's frame.** Six gaps from the board:
``left`` / ``right`` from its outline's lowest / highest x, ``front`` /
``back`` from its lowest / highest y, ``above`` from the top face and
``below`` from the bottom face (the board's standoff). There is no second
origin: the region moves with the board, and the design's origin stays the
only one. In the board's frame the top face is z = 0 and the bottom face
z = -thickness (as the 3D view's true heights).

**Gravity.** A board lying flat has its top face up (gravity along -z); a
vertical board stands on its outline's lowest-y edge (gravity along -y), as
the correlations take a vertical board's height to be its y extent.

**Faces.** Each of the six faces has a condition for the solved air:
``wall`` (the box's wall), ``opening`` (the room's still air beyond) or
``inlet`` (air driven in; the flow and fans come in a later phase).

**Projects saved before the region existed** hold only the box's outside
size and the standoff: :meth:`AirRegion.from_box` places the board in the
middle of the box in plan, on its standoff when one is given, else in the
middle of the box's height.

The region is placed against the board alone (its outline and thickness),
never its parts, so it is the same in the 2D and 3D views and in a run;
whether the parts fit in it is the Checklist's question.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

SIDES = ("left", "right", "front", "back", "above", "below")
SIDE_LABELS = {"left": "Left (−x)", "right": "Right (+x)", "front": "Front (−y)",
               "back": "Back (+y)", "above": "Above (top face)",
               "below": "Below (bottom face)"}
#: Which axis (0 x, 1 y, 2 z) each side bounds, and whether it is the high end.
SIDE_AXIS = {"left": (0, False), "right": (0, True), "front": (1, False),
             "back": (1, True), "above": (2, True), "below": (2, False)}

WALL = "wall"
OPENING = "opening"
INLET = "inlet"
#: A wall that passes no heat (an insulated cover): the air meets it but
#: neither warms nor cools against it.
INSULATED = "insulated"
#: The face over the parts (above) as the next of a stack of identical
#: boards one pitch away (a card cage): it takes this board's own back-face
#: temperatures, and the heat it gives the air is taken off this board's
#: back face, so one board stands for the middle of the stack. Solved air
#: only; on any other side it is an insulated wall.
NEXT_BOARD = "next_board"
FACE_KINDS = (WALL, OPENING, INLET, INSULATED, NEXT_BOARD)
FACE_LABELS = {WALL: "Wall", OPENING: "Open to the room", INLET: "Air in",
               INSULATED: "Insulated wall", NEXT_BOARD: "Next board (a stack)"}

#: Open air: how far the solved air reaches round the board, as a share of
#: the board's larger side, beside it, over its top face (the plume rises)
#: and under its bottom face. Assumed (a common rule for natural convection
#: domains, not measured): far enough that the faces' openings barely steer
#: the flow near the board.
OPEN_SIDE_SHARE = 0.5
OPEN_ABOVE_SHARE = 1.0
OPEN_BELOW_SHARE = 0.5
#: The least clearance the defaults give (mm).
MIN_CLEAR_MM = 5.0


@dataclass(frozen=True)
class Envelope:
    """What of the board the region is placed against (mm, board frame):
    its outline's bounds and its thickness."""
    x0: float
    y0: float
    x1: float
    y1: float
    thickness: float

    @property
    def size(self) -> tuple[float, float, float]:
        return (self.x1 - self.x0, self.y1 - self.y0, self.thickness)

    @property
    def span(self) -> float:
        return max(self.x1 - self.x0, self.y1 - self.y0)


@dataclass(frozen=True)
class AirRegion:
    #: The gaps from the board (mm), in :data:`SIDES` order.
    clear_mm: tuple[float, ...]
    #: Each face's condition, in :data:`SIDES` order.
    faces: tuple[str, ...] = (WALL,) * 6

    def __post_init__(self) -> None:
        if len(self.clear_mm) != 6 or len(self.faces) != 6:
            raise ValueError("an air region has six clearances and six faces")
        object.__setattr__(self, "clear_mm", tuple(float(c) for c in self.clear_mm))
        object.__setattr__(self, "faces", tuple(self.faces))

    # --- reading and writing ------------------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        return {"clear_mm": dict(zip(SIDES, (round(c, 4) for c in self.clear_mm), strict=True)),
                "faces": dict(zip(SIDES, self.faces, strict=True))}

    @classmethod
    def from_dict(cls, d: Mapping[str, Any], fallback: AirRegion) -> AirRegion:
        """A saved region; a side missing or bad keeps *fallback*'s."""
        cm = d.get("clear_mm") if isinstance(d, Mapping) else None
        fc = d.get("faces") if isinstance(d, Mapping) else None
        clear = list(fallback.clear_mm)
        faces = list(fallback.faces)
        for i, s in enumerate(SIDES):
            try:
                v = float(cm[s]) if isinstance(cm, Mapping) and s in cm else None
            except (TypeError, ValueError):
                v = None
            if v is not None and 0.0 <= v < 1e6:
                clear[i] = v
            k = fc.get(s) if isinstance(fc, Mapping) else None
            if k in FACE_KINDS:
                faces[i] = k
        return cls(tuple(clear), tuple(faces))

    # --- defaults -----------------------------------------------------------------------

    @classmethod
    def open_air(cls, env: Envelope) -> AirRegion:
        """Open air: the room's air round the board, every face open."""
        s = max(env.span, 1.0)
        side = max(OPEN_SIDE_SHARE * s, MIN_CLEAR_MM)
        above = max(OPEN_ABOVE_SHARE * s, MIN_CLEAR_MM)
        below = max(OPEN_BELOW_SHARE * s, MIN_CLEAR_MM)
        return cls((side, side, side, side, above, below), (OPENING,) * 6)

    @classmethod
    def from_box(cls, settings, env: Envelope) -> AirRegion:
        """The enclosure as the settings give it (outside length x width x
        height, wall, standoff), with the board in it: the middle in plan; on
        its standoff when given, else in the middle of the height. A board
        that does not fit gets no negative gap: the region is then larger
        than the box (the Checklist says so)."""
        wall = max(settings.box_wall_mm, 0.0)
        li, wi, hi = (max(d - 2 * wall, 0.0) for d in
                      (settings.box_l_mm, settings.box_w_mm, settings.box_h_mm))
        bx, by, t = env.size
        vertical = settings.orientation == "vertical"
        # The box's inside along the board's x, y and its face normal.
        ax, ay, an = (li, hi, wi) if vertical else (li, wi, hi)
        left = right = max(0.5 * (ax - bx), 0.0)
        front = back = max(0.5 * (ay - by), 0.0)
        standoff = max(settings.box_standoff_mm, 0.0)
        if standoff > 0:
            below = standoff
            above = max(an - t - standoff, 0.0)
        else:
            below = above = max(0.5 * (an - t), 0.0)
        return cls((left, right, front, back, above, below), (WALL,) * 6)

    # --- geometry ---------------------------------------------------------------------

    def clear(self, side: str) -> float:
        return self.clear_mm[SIDES.index(side)]

    def face(self, side: str) -> str:
        return self.faces[SIDES.index(side)]

    def with_clear(self, side: str, mm: float) -> AirRegion:
        c = list(self.clear_mm)
        c[SIDES.index(side)] = max(float(mm), 0.0)
        return AirRegion(tuple(c), self.faces)

    def with_face(self, side: str, kind: str) -> AirRegion:
        if kind not in FACE_KINDS:
            raise ValueError(kind)
        f = list(self.faces)
        f[SIDES.index(side)] = kind
        return AirRegion(self.clear_mm, tuple(f))

    def bounds(self, env: Envelope) -> tuple[tuple[float, float, float],
                                             tuple[float, float, float]]:
        """``(lo, hi)`` corners of the region (mm, board frame)."""
        le, ri, fr, ba, ab, be = self.clear_mm
        return ((env.x0 - le, env.y0 - fr, -env.thickness - be),
                (env.x1 + ri, env.y1 + ba, ab))

    def size(self, env: Envelope) -> tuple[float, float, float]:
        """The region's x, y and z extents (mm)."""
        lo, hi = self.bounds(env)
        return (hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2])

    def with_size(self, env: Envelope, axis: int, mm: float) -> AirRegion:
        """The region resized along *axis* (0 x, 1 y, 2 z) to *mm*, its two
        clearances on that axis keeping their ratio (both grow alike when
        both are 0)."""
        lo_side = ("left", "front", "below")[axis]
        hi_side = ("right", "back", "above")[axis]
        free = max(float(mm) - env.size[axis], 0.0)
        a, b = self.clear(lo_side), self.clear(hi_side)
        share = 0.5 if a + b <= 0 else a / (a + b)
        return self.with_clear(lo_side, free * share).with_clear(hi_side, free * (1 - share))

    def box_outside_mm(self, env: Envelope, wall_mm: float,
                       orientation: str) -> tuple[float, float, float]:
        """The enclosure's outside length, width and height (the
        correlations' box) round this region: length along the board's x;
        a flat board's width along its y and height along its normal, a
        vertical board's height along its y and width along its normal."""
        sx, sy, sz = self.size(env)
        w2 = 2 * max(wall_mm, 0.0)
        if orientation == "vertical":
            return (sx + w2, sz + w2, sy + w2)
        return (sx + w2, sy + w2, sz + w2)


def gravity(orientation: str) -> tuple[float, float, float]:
    """The unit gravity vector in the board's frame."""
    return (0.0, -1.0, 0.0) if orientation == "vertical" else (0.0, 0.0, -1.0)


def region_for(settings, env: Envelope) -> AirRegion:
    """The settings' region: as saved; else, with an enclosure, the box's
    (:meth:`AirRegion.from_box`); else the open-air default."""
    fallback = (AirRegion.from_box(settings, env) if settings.enclosure
                else AirRegion.open_air(env))
    saved = getattr(settings, "air_region", None)
    if isinstance(saved, Mapping) and saved:
        return AirRegion.from_dict(saved, fallback)
    return fallback


def sync_box(settings, region: AirRegion, env: Envelope) -> None:
    """Write *region* into *settings*: the region itself, and the box's
    outside size and the board's standoff the correlations read."""
    settings.air_region = region.to_dict()
    settings.box_l_mm, settings.box_w_mm, settings.box_h_mm = (
        round(v, 4) for v in region.box_outside_mm(env, settings.box_wall_mm,
                                                   settings.orientation))
    settings.box_standoff_mm = round(region.clear("below"), 4)


def follow_box(settings, region: AirRegion, env: Envelope) -> AirRegion:
    """*region* after the box's outside length, width or height, its wall
    or the standoff were typed in on the Conditions tab: a size changed
    resizes the region along it (both clearances keeping their ratio, the
    outside size the one typed), a standoff given moves the board up or
    down in the box (the height kept)."""
    wall2 = 2 * max(settings.box_wall_mm, 0.0)
    want = (settings.box_l_mm, settings.box_w_mm, settings.box_h_mm)
    have = region.box_outside_mm(env, settings.box_wall_mm, settings.orientation)
    # The box's length, width and height along the region's axes.
    axes = (0, 2, 1) if settings.orientation == "vertical" else (0, 1, 2)
    r = region
    for dim, axis in enumerate(axes):
        if abs(want[dim] - have[dim]) > 1e-6:
            r = r.with_size(env, axis, max(want[dim] - wall2, env.size[axis]))
    standoff = settings.box_standoff_mm
    if standoff > 0 and abs(standoff - r.clear("below")) > 1e-6:
        inside = r.size(env)[2]
        r = r.with_clear("below", standoff).with_clear(
            "above", max(inside - env.thickness - standoff, 0.0))
    return r


def envelope_of(board, outline=None) -> Envelope:
    """The board's envelope: its outline's bounds (*outline*, else read from
    the board) and the stack-up's thickness."""
    if outline is None:
        from fyta.thermal.build import board_outline
        outline = board_outline(board)
    x0, y0, x1, y1 = outline.bounds
    return Envelope(x0, y0, x1, y1, float(board.stackup.total_thickness_mm))
