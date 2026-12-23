"""A sandbox board: a design made in FYTA, with no CAD files behind it.

A board of a given shape and a stackup, for working out early (before there
is a layout) how hot a part will run on a board like it. As with a Gerber
design, the FYTA project file *is* the design: ``source_kind`` ``"sandbox"``
and the ``sandbox`` section below. Parts are placed by hand (editor mode's
Place Part, :mod:`fyta.placed`) or read from a pick-and-place file, as on
any design.

The ``sandbox`` section (:data:`SANDBOX_SCHEMA` 1; every key but ``layers``
may be left out)::

    {
      "schema": 1,
      "width_mm": 100.0, "height_mm": 80.0,
      "outline": {"shape": "rounded", "corner_mm": 3.0},   # or "rectangle", or
                 # {"shape": "polygon", "points": [[0, 0], [100, 0], ...]}
      "preset": "4-layer",                 # what it started from (information)
      "layers": [                          # copper layers, top to bottom
        {"name": "Top", "copper_mm": 0.035, "gap_below_mm": 0.2,
         "fill": "partial", "coverage": 0.3, "net": "GND"},
        {"name": "Inner 1", "copper_mm": 0.0175, "gap_below_mm": 1.095,
         "fill": "solid", "net": "GND"}, ...],
      "soldermask_mm": {"top": 0.02, "bottom": 0.02},
      "holes": [{"x_mm": 4, "y_mm": 4, "d_mm": 3.2}],      # mounting holes
      "pours": [{"layer": "Top", "x_mm": 10, "y_mm": 10,   # copper rectangles
                 "w_mm": 20, "h_mm": 15, "net": "GND"}],   # (lower-left corner)
      "part_copper_mm": 1.0                # copper under each placed part
    }

Each copper layer is **solid** (copper over the whole board, as a plane or
a pour: one net, ``net``), **partial** (a routed layer: copper over the whole
board at ``coverage`` of copper's conductivity, a uniform stand-in for its
tracks and pours) or **bare** (no copper modelled). **Pours** add copper
rectangles on a layer; each **placed part** stands on copper the size of its
body grown by ``part_copper_mm`` on its side (its pads and the copper round
them; ``null``: none). **Holes** are cut out of the board. The stackups
offered come from ``fyta/data/stackups.json`` (:func:`presets`).

No Qt here.
"""
from __future__ import annotations

import json
import logging
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from fyta.importers.altium.extract import (
    STACK_PLY_COPPER,
    STACK_PLY_DIELECTRIC,
    STACK_PLY_SOLDERMASK,
    ExtractedProject,
    Pt2D,
    RawNet,
    RawRegion,
    RawStackPly,
    RawStackupLayer,
)

log = logging.getLogger(__name__)

SOURCE_KIND = "sandbox"
SANDBOX_SCHEMA = 1

FILL_SOLID = "solid"
FILL_PARTIAL = "partial"
FILL_BARE = "bare"
FILLS = (FILL_BARE, FILL_PARTIAL, FILL_SOLID)
FILL_LABELS = {FILL_BARE: "Bare", FILL_PARTIAL: "Partial", FILL_SOLID: "Solid"}
#: The net a solid or partial layer, or a pour, is given when none is named.
DEFAULT_SOLID_NET = "GND"
#: A partial layer's coverage when none is given, and the range allowed.
DEFAULT_COVERAGE = 0.3
MIN_COVERAGE = 0.01
MAX_COVERAGE = 0.99

OUTLINE_RECTANGLE = "rectangle"
OUTLINE_ROUNDED = "rounded"
OUTLINE_POLYGON = "polygon"
OUTLINES = (OUTLINE_RECTANGLE, OUTLINE_ROUNDED, OUTLINE_POLYGON)
OUTLINE_LABELS = {OUTLINE_RECTANGLE: "Rectangle", OUTLINE_ROUNDED: "Rounded corners",
                  OUTLINE_POLYGON: "Polygon"}
DEFAULT_CORNER_MM = 3.0

#: The board's size, mm: no smaller than a small part, no larger than a
#: large backplane.
MIN_SIZE_MM = 2.0
MAX_SIZE_MM = 1000.0
MIN_LAYERS = 2
MAX_LAYERS = 32
#: A copper layer's thickness and a gap's, mm.
MIN_COPPER_MM = 0.005
MAX_COPPER_MM = 0.5
MAX_GAP_MM = 10.0
#: Copper under each placed part, beyond its body (mm), on a new board.
DEFAULT_PART_COPPER_MM = 1.0
MAX_PART_COPPER_MM = 50.0
#: The dielectric's and soldermask's Dk (signal integrity only: the thermal
#: model does not use them), so the stackup does not report them assumed.
DIELECTRIC_DK = 4.5
SOLDERMASK_DK = 3.5
DEFAULT_SOLDERMASK_MM = 0.02
DEFAULT_WIDTH_MM = 100.0
DEFAULT_HEIGHT_MM = 80.0
DEFAULT_PRESET = "4-layer"
#: Segments in a hole's circle and a quarter of a rounded corner.
_CIRCLE_SEGMENTS = 32
_CORNER_SEGMENTS = 8

#: Written into the design's cache folder whenever the board's definition
#: (or where its placed parts stand) changes; the extract's ``pcbdoc_path``
#: names it, so caches keyed on that file's size and time (fyta.copper)
#: follow the board, not every save of the ``.fyta``.
INPUTS_STAMP_NAME = "sandbox_inputs.json"
#: The copper layer ids FYPA's records use: 1 top, 2..31 inner, 32 bottom.
TOP_ID, BOTTOM_ID = 1, 32
#: The net of the copper a placed part stands on: ``<designator>_PAD``.
PART_COPPER_SUFFIX = "_PAD"


def _num(d: Mapping[str, Any], key: str, default: float) -> float:
    try:
        v = float(d.get(key, default))
    except (TypeError, ValueError):
        return default
    return v if math.isfinite(v) else default


@dataclass
class SandboxLayer:
    """One copper layer and the dielectric under it (``gap_below_mm``; 0 on
    the bottom layer)."""
    name: str
    copper_mm: float = 0.035
    gap_below_mm: float = 0.0
    fill: str = FILL_BARE
    net: str = ""
    #: A partial layer's share of copper (0 - 1).
    coverage: float = DEFAULT_COVERAGE

    @property
    def solid(self) -> bool:
        return self.fill == FILL_SOLID

    @property
    def partial(self) -> bool:
        return self.fill == FILL_PARTIAL

    @property
    def has_copper(self) -> bool:
        """Copper over the whole board, solid or partial."""
        return self.fill in (FILL_SOLID, FILL_PARTIAL)

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {"name": self.name, "copper_mm": float(self.copper_mm),
                             "gap_below_mm": float(self.gap_below_mm), "fill": self.fill}
        if self.has_copper:
            d["net"] = self.net or DEFAULT_SOLID_NET
        if self.partial:
            d["coverage"] = float(self.coverage)
        return d

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> SandboxLayer:
        fill = str(d.get("fill", FILL_BARE)).lower()
        return cls(name=str(d.get("name") or "").strip(),
                   copper_mm=_num(d, "copper_mm", 0.035),
                   gap_below_mm=_num(d, "gap_below_mm", 0.0),
                   fill=fill if fill in FILLS else FILL_BARE,
                   net=str(d.get("net") or "").strip(),
                   coverage=_num(d, "coverage", DEFAULT_COVERAGE))


@dataclass
class SandboxHole:
    """A mounting hole: its centre and diameter (mm), cut out of the board."""
    x_mm: float
    y_mm: float
    d_mm: float = 3.2

    def to_dict(self) -> dict[str, Any]:
        return {"x_mm": float(self.x_mm), "y_mm": float(self.y_mm), "d_mm": float(self.d_mm)}

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> SandboxHole:
        return cls(_num(d, "x_mm", 0.0), _num(d, "y_mm", 0.0), _num(d, "d_mm", 3.2))


@dataclass
class SandboxPour:
    """A copper rectangle on a layer: its lower-left corner and size (mm)."""
    layer: str
    x_mm: float
    y_mm: float
    w_mm: float
    h_mm: float
    net: str = DEFAULT_SOLID_NET

    def to_dict(self) -> dict[str, Any]:
        return {"layer": self.layer, "x_mm": float(self.x_mm), "y_mm": float(self.y_mm),
                "w_mm": float(self.w_mm), "h_mm": float(self.h_mm),
                "net": self.net or DEFAULT_SOLID_NET}

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> SandboxPour:
        return cls(layer=str(d.get("layer") or ""), x_mm=_num(d, "x_mm", 0.0),
                   y_mm=_num(d, "y_mm", 0.0), w_mm=_num(d, "w_mm", 0.0),
                   h_mm=_num(d, "h_mm", 0.0),
                   net=str(d.get("net") or DEFAULT_SOLID_NET).strip() or DEFAULT_SOLID_NET)


@dataclass
class SandboxBoard:
    """A sandbox board's definition (the ``sandbox`` section, read)."""
    width_mm: float = DEFAULT_WIDTH_MM
    height_mm: float = DEFAULT_HEIGHT_MM
    layers: list[SandboxLayer] = field(default_factory=list)
    soldermask_top_mm: float = DEFAULT_SOLDERMASK_MM
    soldermask_bottom_mm: float = DEFAULT_SOLDERMASK_MM
    preset: str = ""
    outline: str = OUTLINE_RECTANGLE
    corner_mm: float = DEFAULT_CORNER_MM
    #: A polygon outline's corners (mm), in order.
    points: list[tuple[float, float]] = field(default_factory=list)
    holes: list[SandboxHole] = field(default_factory=list)
    pours: list[SandboxPour] = field(default_factory=list)
    #: Copper under each placed part beyond its body (mm); None: none.
    part_copper_mm: float | None = DEFAULT_PART_COPPER_MM

    # --- what it is ----------------------------------------------------------------

    @property
    def n_layers(self) -> int:
        return len(self.layers)

    def layer_ids(self) -> list[int]:
        """FYPA's copper layer ids, top to bottom: 1, 2, 3 ... 32."""
        n = len(self.layers)
        return [TOP_ID if i == 0 else BOTTOM_ID if i == n - 1 else i + 1 for i in range(n)]

    @property
    def thickness_mm(self) -> float:
        """Copper and laminate, top to bottom (the soldermask left out, as a
        fabricator's board thickness)."""
        return sum(L.copper_mm for L in self.layers) + sum(
            L.gap_below_mm for L in self.layers[:-1])

    def size(self) -> tuple[float, float]:
        """Width and height: a polygon's extent, else the rectangle's."""
        if self.outline == OUTLINE_POLYGON and len(self.points) >= 3:
            xs = [p[0] for p in self.points]
            ys = [p[1] for p in self.points]
            return max(xs) - min(xs), max(ys) - min(ys)
        return self.width_mm, self.height_mm

    def describe(self) -> str:
        solid = sum(1 for L in self.layers if L.solid)
        w, h = self.size()
        shape = "" if self.outline == OUTLINE_RECTANGLE else \
            f" ({OUTLINE_LABELS[self.outline].lower()})"
        return (f"{w:g} x {h:g} mm{shape}, {self.n_layers} layers ({solid} solid), "
                f"{self.thickness_mm:.2f} mm thick")

    def outline_polygon(self):
        """The board's shape (shapely), holes left in; ``ValueError`` for a
        polygon that is not one."""
        import shapely
        if self.outline == OUTLINE_POLYGON:
            if len(self.points) < 3:
                raise ValueError("A polygon outline needs at least three corners.")
            poly = shapely.Polygon(self.points)
            if not poly.is_valid or poly.area <= 0:
                raise ValueError("The polygon outline crosses itself or has no area.")
            from shapely.geometry.polygon import orient
            return orient(poly)
        w, h = float(self.width_mm), float(self.height_mm)
        if self.outline == OUTLINE_ROUNDED and self.corner_mm > 0:
            r = min(float(self.corner_mm), 0.5 * min(w, h) - 1e-6)
            return shapely.box(r, r, w - r, h - r).buffer(r, quad_segs=_CORNER_SEGMENTS)
        return shapely.box(0.0, 0.0, w, h)

    def board_polygon(self):
        """The board less its holes (shapely)."""
        import shapely
        poly = self.outline_polygon()
        cuts = [hole_polygon(h) for h in self.holes if h.d_mm > 0]
        return poly.difference(shapely.union_all(cuts)) if cuts else poly

    def problems(self) -> list[str]:
        """What stops the board being made; empty when it can be."""
        out = []
        if self.outline not in OUTLINES:
            out.append(f"Unknown outline {self.outline!r}.")
        poly = None
        if self.outline == OUTLINE_POLYGON:
            try:
                poly = self.outline_polygon()
            except ValueError as e:
                out.append(str(e))
        w, h = self.size()
        for what, v in (("width", w), ("height", h)):
            if not MIN_SIZE_MM <= v <= MAX_SIZE_MM:
                out.append(f"The board's {what} must be {MIN_SIZE_MM:g} to {MAX_SIZE_MM:g} mm.")
        if self.outline == OUTLINE_ROUNDED and not 0 <= self.corner_mm <= 0.5 * min(w, h):
            out.append("The corner radius must be at most half the board's smaller side.")
        if not MIN_LAYERS <= len(self.layers) <= MAX_LAYERS:
            out.append(f"A board has {MIN_LAYERS} to {MAX_LAYERS} copper layers.")
        names = [L.name for L in self.layers]
        if any(not n for n in names):
            out.append("Every copper layer needs a name.")
        dup = sorted({n for n in names if n and names.count(n) > 1})
        if dup:
            out.append(f"Copper layer names must differ ({', '.join(dup)}).")
        for i, L in enumerate(self.layers):
            label = L.name or f"Layer {i + 1}"
            if not MIN_COPPER_MM <= L.copper_mm <= MAX_COPPER_MM:
                out.append(f"{label}: copper must be {MIN_COPPER_MM * 1000:g} to "
                           f"{MAX_COPPER_MM * 1000:g} µm.")
            if i + 1 < len(self.layers) and not 0.0 < L.gap_below_mm <= MAX_GAP_MM:
                out.append(f"{label}: the dielectric below must be more than 0 and at most "
                           f"{MAX_GAP_MM:g} mm.")
            if L.partial and not MIN_COVERAGE <= L.coverage <= MAX_COVERAGE:
                out.append(f"{label}: a partial layer's coverage must be "
                           f"{MIN_COVERAGE:.0%} to {MAX_COVERAGE:.0%}.")
        if not out:
            if poly is None:
                poly = self.outline_polygon()
            for k, hole in enumerate(self.holes, 1):
                if hole.d_mm <= 0:
                    out.append(f"Hole {k}: its diameter must be more than 0.")
                elif not poly.contains(hole_polygon(hole)):
                    out.append(f"Hole {k} is not wholly inside the board.")
            for k, p in enumerate(self.pours, 1):
                if p.layer not in names:
                    out.append(f"Pour {k} is on {p.layer or 'no layer'}, which the board has "
                               "not got.")
                elif p.w_mm <= 0 or p.h_mm <= 0:
                    out.append(f"Pour {k} needs a width and a height.")
                elif not poly.intersects(_rect(p.x_mm, p.y_mm, p.w_mm, p.h_mm)):
                    out.append(f"Pour {k} is off the board.")
        if self.part_copper_mm is not None and \
                not 0.0 <= self.part_copper_mm <= MAX_PART_COPPER_MM:
            out.append(f"The copper under the parts must reach 0 to {MAX_PART_COPPER_MM:g} mm "
                       "beyond them.")
        return out

    # --- the section ---------------------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        layers = [L.to_dict() for L in self.layers]
        if layers:
            layers[-1]["gap_below_mm"] = 0.0
        w, h = self.size()
        d: dict[str, Any] = {"schema": SANDBOX_SCHEMA, "width_mm": float(w),
                             "height_mm": float(h), "layers": layers,
                             "soldermask_mm": {"top": float(self.soldermask_top_mm),
                                               "bottom": float(self.soldermask_bottom_mm)},
                             "part_copper_mm": None if self.part_copper_mm is None
                             else float(self.part_copper_mm)}
        if self.outline == OUTLINE_ROUNDED:
            d["outline"] = {"shape": OUTLINE_ROUNDED, "corner_mm": float(self.corner_mm)}
        elif self.outline == OUTLINE_POLYGON:
            d["outline"] = {"shape": OUTLINE_POLYGON,
                            "points": [[float(x), float(y)] for x, y in self.points]}
        if self.holes:
            d["holes"] = [hole.to_dict() for hole in self.holes]
        if self.pours:
            d["pours"] = [p.to_dict() for p in self.pours]
        if self.preset:
            d["preset"] = self.preset
        return d

    @classmethod
    def from_dict(cls, d: Mapping[str, Any] | None) -> SandboxBoard:
        """The section read; ``ValueError`` for one this FYTA can't read."""
        if not isinstance(d, Mapping) or not d:
            raise ValueError("The design has no sandbox board in it.")
        if int(d.get("schema", 1)) > SANDBOX_SCHEMA:
            raise ValueError("The sandbox board was written by a newer FYTA.")
        sm = d.get("soldermask_mm")
        sm = sm if isinstance(sm, Mapping) else {}
        ol = d.get("outline")
        ol = ol if isinstance(ol, Mapping) else {}
        shape = str(ol.get("shape", OUTLINE_RECTANGLE)).lower()
        points: list[tuple[float, float]] = []
        for p in ol.get("points") or ():
            try:
                points.append((float(p[0]), float(p[1])))
            except (TypeError, ValueError, IndexError):
                continue
        part_cu = d.get("part_copper_mm", DEFAULT_PART_COPPER_MM)
        try:
            part_copper = None if part_cu is None else float(part_cu)
        except (TypeError, ValueError):
            part_copper = DEFAULT_PART_COPPER_MM
        return cls(width_mm=_num(d, "width_mm", DEFAULT_WIDTH_MM),
                   height_mm=_num(d, "height_mm", DEFAULT_HEIGHT_MM),
                   layers=[SandboxLayer.from_dict(L) for L in d.get("layers") or ()
                           if isinstance(L, Mapping)],
                   soldermask_top_mm=max(_num(sm, "top", 0.0), 0.0),
                   soldermask_bottom_mm=max(_num(sm, "bottom", 0.0), 0.0),
                   preset=str(d.get("preset") or ""),
                   outline=shape if shape in OUTLINES else OUTLINE_RECTANGLE,
                   corner_mm=_num(ol, "corner_mm", DEFAULT_CORNER_MM),
                   points=points,
                   holes=[SandboxHole.from_dict(h) for h in d.get("holes") or ()
                          if isinstance(h, Mapping)],
                   pours=[SandboxPour.from_dict(p) for p in d.get("pours") or ()
                          if isinstance(p, Mapping)],
                   part_copper_mm=part_copper)

    # --- the stackup editor's changes ---------------------------------------------------

    def ply_names(self) -> list[tuple[str, int, str]]:
        """``(ply name, layer index, "copper" / "gap")`` of each copper ply and
        the dielectric under it, as :func:`stack_plies` names them (the names
        the Stackup tab's thickness changes are kept under)."""
        out = []
        for i, L in enumerate(self.layers):
            out.append((L.name, i, "copper"))
            if i + 1 < len(self.layers):
                out.append((gap_name(i), i, "gap"))
        return out

    def with_overrides(self, overrides: Mapping[str, Mapping[str, float]] | None
                       ) -> SandboxBoard:
        """This board with the Stackup tab's ply thicknesses written in (the
        project's ``stackup_overrides``), so the board's own definition
        holds them; the soldermask plies too."""
        if not overrides:
            return self
        layers = [replace(L) for L in self.layers]
        for name, i, kind in self.ply_names():
            t = (overrides.get(name) or {}).get("thickness_mm")
            if t is None or t <= 0:
                continue
            if kind == "copper":
                layers[i].copper_mm = float(t)
            else:
                layers[i].gap_below_mm = float(t)
        top = (overrides.get(MASK_TOP) or {}).get("thickness_mm", self.soldermask_top_mm)
        bot = (overrides.get(MASK_BOTTOM) or {}).get("thickness_mm", self.soldermask_bottom_mm)
        return replace(self, layers=layers, soldermask_top_mm=float(top),
                       soldermask_bottom_mm=float(bot))

    def with_pour(self, pour: SandboxPour) -> SandboxBoard:
        """This board with *pour* added (editor mode's Place Copper)."""
        return replace(self, pours=[*self.pours, pour])


MASK_TOP = "Top Solder"
MASK_BOTTOM = "Bottom Solder"


def gap_name(i: int) -> str:
    """The dielectric ply under copper layer *i* (from 0)."""
    return f"Dielectric {i + 1}"


def _rect(x: float, y: float, w: float, h: float):
    import shapely
    return shapely.box(x, y, x + w, y + h)


def hole_polygon(hole: SandboxHole):
    import shapely
    return shapely.Point(hole.x_mm, hole.y_mm).buffer(
        0.5 * hole.d_mm, quad_segs=_CIRCLE_SEGMENTS // 4)


# --- the stackups offered -----------------------------------------------------------

@dataclass(frozen=True)
class Preset:
    name: str
    description: str
    layers: tuple[SandboxLayer, ...]
    soldermask_mm: float

    @property
    def thickness_mm(self) -> float:
        return SandboxBoard(layers=list(self.layers)).thickness_mm


def presets() -> dict[str, Preset]:
    """The stackups in ``fyta/data/stackups.json``, by name, in its order."""
    from fyta.thermal.materials import _load
    data = _load("stackups.json")
    mask = float(data.get("soldermask_mm", DEFAULT_SOLDERMASK_MM))
    out = {}
    for name, s in data["stackups"].items():
        out[name] = Preset(name=name, description=str(s.get("description", "")),
                           layers=tuple(SandboxLayer.from_dict(L) for L in s["layers"]),
                           soldermask_mm=mask)
    return out


def board_from_preset(name: str = DEFAULT_PRESET, width_mm: float = DEFAULT_WIDTH_MM,
                      height_mm: float = DEFAULT_HEIGHT_MM) -> SandboxBoard:
    """A rectangular board of the given size with stackup *name*
    (:func:`presets`)."""
    p = presets()[name]
    return SandboxBoard(width_mm=width_mm, height_mm=height_mm,
                        layers=[replace(L) for L in p.layers],
                        soldermask_top_mm=p.soldermask_mm,
                        soldermask_bottom_mm=p.soldermask_mm, preset=name)


def matching_preset(board: SandboxBoard) -> str | None:
    """The preset whose stackup *board* has (names, copper, gaps, fills and
    the soldermask), or None when it has been changed."""
    def key(layers: Sequence[SandboxLayer]) -> list[tuple]:
        return [(L.name, round(L.copper_mm, 6),
                 round(L.gap_below_mm if i + 1 < len(layers) else 0.0, 6), L.fill,
                 round(L.coverage, 6) if L.partial else None)
                for i, L in enumerate(layers)]
    for name, p in presets().items():
        if key(p.layers) == key(board.layers) and \
                abs(p.soldermask_mm - board.soldermask_top_mm) < 1e-9 and \
                abs(p.soldermask_mm - board.soldermask_bottom_mm) < 1e-9:
            return name
    return None


# --- the board record ---------------------------------------------------------------

def stack_plies(board: SandboxBoard) -> tuple[RawStackPly, ...]:
    """The ply-by-ply stack, top to bottom."""
    out: list[RawStackPly] = []
    if board.soldermask_top_mm > 0:
        out.append(RawStackPly(name=MASK_TOP, kind=STACK_PLY_SOLDERMASK,
                               thickness_mm=board.soldermask_top_mm, dk=SOLDERMASK_DK))
    ids = board.layer_ids()
    for i, L in enumerate(board.layers):
        out.append(RawStackPly(name=L.name, kind=STACK_PLY_COPPER, thickness_mm=L.copper_mm,
                               layer_id=ids[i]))
        if i + 1 < len(board.layers):
            out.append(RawStackPly(name=gap_name(i), kind=STACK_PLY_DIELECTRIC,
                                   thickness_mm=L.gap_below_mm, dk=DIELECTRIC_DK))
    if board.soldermask_bottom_mm > 0:
        out.append(RawStackPly(name=MASK_BOTTOM, kind=STACK_PLY_SOLDERMASK,
                               thickness_mm=board.soldermask_bottom_mm, dk=SOLDERMASK_DK))
    return tuple(out)


def _ring(coords) -> tuple[Pt2D, ...]:
    pts = [Pt2D(float(x), float(y)) for x, y in coords]
    if len(pts) > 1 and pts[0] == pts[-1]:
        pts = pts[:-1]
    return tuple(pts)


def _polygons(geom) -> list:
    if geom is None or geom.is_empty:
        return []
    if geom.geom_type == "Polygon":
        return [geom]
    return [p for g in getattr(geom, "geoms", ()) for p in _polygons(g)]


def part_copper_polygons(board: SandboxBoard, placed: Sequence[Mapping[str, Any]],
                         region=None) -> list[tuple[str, int, Any]]:
    """``(designator, layer id, polygon)`` of the copper each placed part
    stands on: its body grown by ``part_copper_mm`` (square corners), on its
    side, within the board (*region*, :meth:`SandboxBoard.board_polygon`)."""
    import shapely

    from fyta.placed import SIDE_BOTTOM, placed_parts
    if board.part_copper_mm is None or not board.layers:
        return []
    region = board.board_polygon() if region is None else region
    ids = board.layer_ids()
    out = []
    for p in placed_parts(placed):
        body = shapely.Polygon([(q.x, q.y) for q in p.corners()])
        if board.part_copper_mm > 0:
            body = body.buffer(board.part_copper_mm, join_style="mitre")
        cu = body.intersection(region)
        if not cu.is_empty:
            out.append((p.designator, ids[-1] if p.side == SIDE_BOTTOM else ids[0], cu))
    return out


def board_extract(board: SandboxBoard, design: str | Path, stamp: str | Path | None = None,
                  placed: Sequence[Mapping[str, Any]] = ()) -> ExtractedProject:
    """*board* as the record the rest of FYTA reads: its outline, its holes
    (board cut-outs), its stackup, and its copper: the board's shape on each
    solid or partial layer (a partial one at its coverage of copper's
    conductivity: ``copper_coverage``), its pours, and the copper under each
    of the *placed* parts (the project's ``placed_parts``).

    ``ValueError`` when the board can't be made (:meth:`SandboxBoard.problems`)."""
    bad = board.problems()
    if bad:
        raise ValueError(" ".join(bad))
    design = Path(design)
    shape = board.outline_polygon()
    region = board.board_polygon()
    outline = _ring(shape.exterior.coords)
    ids = board.layer_ids()
    by_name = {L.name: ids[i] for i, L in enumerate(board.layers)}
    nets = [""]

    def net(name: str) -> int:
        if name not in nets:
            nets.append(name)
        return nets.index(name)

    def regions_of(geom, layer_id: int, net_name: str) -> list[RawRegion]:
        return [RawRegion(outline=_ring(p.exterior.coords),
                          holes=tuple(_ring(r.coords) for r in p.interiors),
                          layer_id=layer_id, net_index=net(net_name), kind=0,
                          is_polygon_outline=False, is_keepout=False, is_board_cutout=False)
                for p in _polygons(geom)]

    regions: list[RawRegion] = []
    for i, L in enumerate(board.layers):
        if L.has_copper:
            regions += regions_of(region, ids[i], L.net or DEFAULT_SOLID_NET)
    for p in board.pours:
        regions += regions_of(_rect(p.x_mm, p.y_mm, p.w_mm, p.h_mm).intersection(region),
                              by_name[p.layer], p.net or DEFAULT_SOLID_NET)
    for des, lid, cu in part_copper_polygons(board, placed, region):
        regions += regions_of(cu, lid, des + PART_COPPER_SUFFIX)
    from fyta.importers.altium.extract import NO_NET
    for hole in board.holes:
        regions.append(RawRegion(outline=_ring(hole_polygon(hole).exterior.coords), holes=(),
                                 layer_id=TOP_ID, net_index=NO_NET, kind=0,
                                 is_polygon_outline=False, is_keepout=False,
                                 is_board_cutout=True))
    stackup = tuple(
        RawStackupLayer(layer_id=ids[i], name=L.name, copper_thickness_mm=L.copper_mm,
                        dielectric_thickness_mm=L.gap_below_mm if i + 1 < len(ids) else 0.0,
                        next_layer_id=ids[i + 1] if i + 1 < len(ids) else 0,
                        is_plane=False, plane_net_name=None, mech_enabled=True,
                        dielectric_dk=DIELECTRIC_DK if i + 1 < len(ids) else None)
        for i, L in enumerate(board.layers))
    notes = []
    bare = [L.name for L in board.layers if L.fill == FILL_BARE]
    if bare:
        notes.append(f"Sandbox board: {', '.join(bare)} bare (no copper modelled but pours "
                     "and the copper under the parts), so the heat their tracks would "
                     "spread is left out.")
    partial = [f"{L.name} {L.coverage:.0%}" for L in board.layers if L.partial]
    if partial:
        notes.append(f"Sandbox board: {', '.join(partial)} copper, as a uniform sheet over "
                     "the board (its pours and the copper under the parts too).")
    return ExtractedProject(
        prjpcb_path=design, pcbdoc_path=Path(stamp) if stamp is not None else design,
        tracks=(), arcs=(), vias=(), pads=(), regions=tuple(regions), shape_based_regions=(),
        fills=(), pcb_components=(), nets=tuple(RawNet(n) for n in nets), stackup=stackup,
        sch_components=(), board_outline=outline, stack_plies=stack_plies(board),
        load_notes=tuple(notes),
        copper_coverage=tuple((ids[i], float(L.coverage))
                              for i, L in enumerate(board.layers) if L.partial))


def _write_stamp(cache_dir: Path, inputs: Mapping[str, Any]) -> Path:
    """The inputs stamp, rewritten only when what the copper is made from
    changed."""
    stamp = cache_dir / INPUTS_STAMP_NAME
    text = json.dumps(dict(inputs), sort_keys=True, indent=1)
    try:
        if not stamp.is_file() or stamp.read_text(encoding="utf-8") != text:
            cache_dir.mkdir(parents=True, exist_ok=True)
            stamp.write_text(text, encoding="utf-8")
    except OSError as e:
        log.warning("Couldn't write %s (%s).", stamp, e)
    return stamp


def _stamp_inputs(board: SandboxBoard, placed: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """What the board record is made from: the board and, when parts stand
    on copper, where each placed part is."""
    from fyta.placed import placed_parts
    parts = [] if board.part_copper_mm is None else [
        [p.designator, p.x_mm, p.y_mm, p.w_mm, p.h_mm, p.rotation_deg, p.side]
        for p in placed_parts(placed)]
    return {"board": board.to_dict(), "parts": parts}


# --- the design file ----------------------------------------------------------------

def read_sandbox(path: str | Path) -> SandboxBoard:
    """The board a sandbox design (``.fyta``) defines. ``ValueError`` when
    it is not one."""
    from fyta.project_file import ProjectFile
    p = Path(path)
    pf = ProjectFile.load(p)
    if pf.source_kind != SOURCE_KIND:
        raise ValueError(f"{p.name} is not a sandbox board.")
    return SandboxBoard.from_dict(pf.sandbox)


def load_sandbox_design(path: str | Path, *, cache_dir: str | Path | None = None
                        ) -> ExtractedProject:
    """The board record of the sandbox design at *path*
    (:func:`board_extract`, with its placed parts' copper), with an inputs
    stamp in *cache_dir*. Read as the window reads its setup
    (:func:`fyta.project_file.load_beside`): the per-user copy when it is
    newer (the board's folder could not be written)."""
    from fyta.project_file import load_beside
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Sandbox board not found: {p}")
    pf = load_beside(p)
    if pf.source_kind != SOURCE_KIND:
        raise ValueError(f"{p.name} is not a sandbox board.")
    board = SandboxBoard.from_dict(pf.sandbox)
    placed = pf.placed_parts
    stamp = _write_stamp(Path(cache_dir), _stamp_inputs(board, placed)) \
        if cache_dir is not None else None
    return board_extract(board, p, stamp, placed)


def save_sandbox_design(out_path: str | Path, board: SandboxBoard, *,
                        fold_overrides: bool = True, keep_setup: bool = True) -> Path:
    """Write *board* as the sandbox design at *out_path* (``.fyta`` added)
    and return its path. An existing sandbox design there keeps its parts,
    settings and scenarios (unless *keep_setup* is False: a new board in its
    place); with *fold_overrides* the Stackup tab's ply thicknesses it held
    are taken as written into *board* and cleared. A file there that is
    another design's (a project file, a Gerber design) is refused
    (``ValueError``), as are boards that can't be made."""
    from fyta.importers.gerber.design import design_path_for
    from fyta.project_file import ProjectFile

    bad = board.problems()
    if bad:
        raise ValueError(" ".join(bad))
    out = design_path_for(out_path)
    pf = None
    if out.is_file():
        try:
            pf = ProjectFile.load(out, allow_shares=True)     # written over
        except (OSError, ValueError):
            pf = None
        if pf is not None and pf.source_kind != SOURCE_KIND:
            raise ValueError(f"{out.name} is another design's file; choose another name "
                             "for the sandbox board.")
    if pf is None or not keep_setup:
        pf = ProjectFile()
    elif fold_overrides:
        names = {n for n, _i, _k in board.ply_names()} | {MASK_TOP, MASK_BOTTOM}
        pf.stackup_overrides = {k: v for k, v in pf.stackup_overrides.items()
                                if k not in names}
    pf.design_path = str(out.resolve())
    pf.source_kind = SOURCE_KIND
    pf.variant = None
    pf.sandbox = board.to_dict()
    out.parent.mkdir(parents=True, exist_ok=True)
    pf.save(out)
    return out


def create_sandbox_design(out_path: str | Path, *, preset: str = DEFAULT_PRESET,
                          width_mm: float = DEFAULT_WIDTH_MM,
                          height_mm: float = DEFAULT_HEIGHT_MM) -> Path:
    """A new sandbox design with stackup *preset* (:func:`presets`), in
    place of any sandbox design at *out_path*."""
    return save_sandbox_design(out_path, board_from_preset(preset, width_mm, height_mm),
                               keep_setup=False)


def parts_off_board(board: SandboxBoard, placed: Sequence[Mapping[str, Any]]) -> list[str]:
    """Designators of placed parts (the project's ``placed_parts``) whose
    centre is off *board* (or in one of its holes): what a smaller board
    would leave hanging."""
    import shapely
    try:
        region = board.board_polygon()
    except ValueError:
        return []
    out = []
    for d in placed:
        try:
            x, y = float(d.get("x_mm", 0.0)), float(d.get("y_mm", 0.0))
        except (TypeError, ValueError):
            continue
        if not region.buffer(1e-9).contains(shapely.Point(x, y)):
            out.append(str(d.get("designator", "?")))
    return out


def parse_points(text: str) -> list[tuple[float, float]]:
    """A polygon's corners from text, one ``x, y`` per line (mm; spaces,
    commas or semicolons between). ``ValueError`` names the line it can't
    read."""
    out = []
    for n, line in enumerate(text.splitlines(), 1):
        line = line.strip()
        if not line:
            continue
        bits = [b for b in line.replace(";", " ").replace(",", " ").split() if b]
        try:
            if len(bits) != 2:
                raise ValueError
            out.append((float(bits[0]), float(bits[1])))
        except ValueError:
            raise ValueError(f"Line {n} of the outline ({line!r}) is not 'x, y'.") from None
    return out


def format_points(points: Sequence[tuple[float, float]]) -> str:
    return "\n".join(f"{x:g}, {y:g}" for x, y in points)


__all__ = ["SOURCE_KIND", "SandboxBoard", "SandboxLayer", "SandboxHole", "SandboxPour",
           "Preset", "presets", "board_from_preset", "matching_preset", "board_extract",
           "load_sandbox_design", "save_sandbox_design", "create_sandbox_design",
           "read_sandbox", "parts_off_board", "part_copper_polygons", "parse_points",
           "format_points"]
