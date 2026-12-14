# FYTA's own. The colour choices and the order the layers are laid down in follow
# VisualGerber's Realistic style (github.com/WeSpeakEnglish/VisualGerber, index.html:
# MASKS, FINISH, composeSide), Copyright (c) 2026 Aleksei Tertychnyi, MIT License;
# see NOTICE. AGPL-3.0-or-later; see NOTICE.
"""The realistic board: the board view drawn as the manufactured board looks.

The board is solder mask over laminate. Copper under the mask shows through
it as a lighter, slightly raised trace; where the mask is open the copper is
bare in its surface finish (ENIG gold, HASL silver or bare copper) and the
laminate shows where no copper is; the silkscreen is printed on the mask and
cut back from the openings; and the drilled holes are dark (a tented via's,
under the mask, a mask-coloured dimple). In 3D the board is one solid of its
true thickness, its edges laminate, each face drawn so.

Drawing is the GL viewer's lit pass (:mod:`fyta.viewer.lit_surface`), so the
gold catches the light as the board turns. Each face, back to front:

1. the face of the board, in the mask colour (the solid, in 3D);
2. the outer layer's copper (the viewer's own copper buffer) and its edges'
   bevels, in the mask-over-copper colour;
3. the silkscreen;
4. the mask openings, in the laminate's colour;
5. the copper in the openings and its bevels, in the finish;
6. the drilled holes.

:class:`RealisticLook` holds the choices (mask, finish, silkscreen), as
VisualGerber offers them; :class:`RealisticBoard` builds and keeps one
design's geometry.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np

from fyta.viewer.lit_surface import (
    SurfaceDraw,
    bevel_strips,
    flat_vertices,
    wall_vertices,
)

log = logging.getLogger(__name__)

TOP = "top"
BOTTOM = "bottom"

#: ``(key, label, colour)`` choices, VisualGerber's.
MASK_COLOURS: list[tuple[str, str, str]] = [
    ("green", "Green", "#1d5a2c"), ("red", "Red", "#8f1f1f"), ("blue", "Blue", "#1d3f8f"),
    ("black", "Black", "#151515"), ("white", "White", "#efefef"),
    ("purple", "Purple", "#4b2a73"), ("yellow", "Yellow", "#d7b81c")]
FINISHES: list[tuple[str, str, str]] = [
    ("enig", "ENIG (gold)", "#d1a85a"), ("hasl", "HASL (silver)", "#c9ccd1"),
    ("copper", "Bare copper", "#c27a45")]
SILK_COLOURS: list[tuple[str, str, str]] = [
    ("white", "White", "#f4f4f2"), ("black", "Black", "#1b1b1b"),
    ("yellow", "Yellow", "#f1d23a")]
COPPER_RAW = "#c27a45"
LAMINATE = "#b8a46e"
HOLE = "#16181c"

#: How each finish takes the light: ``(gloss, highlight)``.
_FINISH_SHINE = {"enig": (0.72, 1.0), "hasl": (0.62, 0.9), "copper": (0.55, 0.8)}


def _hex(h: str) -> np.ndarray:
    h = h.lstrip("#")
    return np.array([int(h[i:i + 2], 16) / 255.0 for i in (0, 2, 4)])


def _mix(a: np.ndarray, b: np.ndarray, t: float) -> np.ndarray:
    return a * (1 - t) + b * t


def _rgba(c: np.ndarray, a: float = 1.0) -> tuple[float, float, float, float]:
    c = np.clip(c, 0.0, 1.0)
    return float(c[0]), float(c[1]), float(c[2]), float(a)


def _choice(table: list[tuple[str, str, str]], key: str) -> str:
    return next((c for k, _l, c in table if k == key), table[0][2])


@dataclass(frozen=True)
class RealisticLook:
    """The realistic board's colours: the mask, the finish of bare copper
    and the silkscreen (keys of :data:`MASK_COLOURS`, :data:`FINISHES`,
    :data:`SILK_COLOURS`)."""
    mask: str = "green"
    finish: str = "enig"
    silk: str = "white"

    @property
    def light_mask(self) -> bool:
        return self.mask in ("white", "yellow")

    def mask_rgb(self) -> np.ndarray:
        """The mask over bare laminate (VisualGerber darkens all but the
        light masks a little: the laminate under it is dark)."""
        c = _hex(_choice(MASK_COLOURS, self.mask))
        return c if self.light_mask else _mix(c, np.zeros(3), 0.25)

    def relief_rgb(self) -> np.ndarray:
        """The mask over copper: lighter, a little warm (the copper shows
        through)."""
        base = _hex(_choice(MASK_COLOURS, self.mask))
        if self.light_mask:
            return _mix(base, _hex(COPPER_RAW), 0.12)
        # A little lighter (VisualGerber's 7 % toward white) and a trace of the
        # copper's warmth, which on a dark mask alone would read as brown.
        lit = _mix(_mix(base, np.ones(3), 0.08), _hex(COPPER_RAW), 0.06)
        return np.clip(lit * 1.12, 0, 1)

    def finish_rgb(self) -> np.ndarray:
        return _hex(_choice(FINISHES, self.finish))

    def silk_rgb(self) -> np.ndarray:
        return _hex(_choice(SILK_COLOURS, self.silk))

    def silk_hex(self) -> str:
        return _choice(SILK_COLOURS, self.silk)

    def tent_rgb(self) -> np.ndarray:
        """A tented hole: the mask sunk into it, in shadow."""
        return self.mask_rgb() * 0.55


def look_from_dict(d) -> RealisticLook:
    """A :class:`RealisticLook` from saved settings, unknown keys dropped."""
    if not isinstance(d, dict):
        return RealisticLook()
    ok = {"mask": {k for k, _l, _c in MASK_COLOURS}, "finish": {k for k, _l, _c in FINISHES},
          "silk": {k for k, _l, _c in SILK_COLOURS}}
    return RealisticLook(**{k: str(d[k]) for k in ok if str(d.get(k)) in ok[k]})


class RealisticBoard:
    """One design's realistic geometry, built once (the bare copper takes
    the copper and the mask openings' overlap, a second or so on a large
    board) and handed to the viewer's lit pass.

    *board_tris* is the board's face, ``(3k, 2)``; *outline* its shape;
    *shapes* the copper by ``(layer id, net)``; *features* the Board
    Features geometry (:class:`fyta.viewer.features.BoardFeatures`); *outer*
    the top and bottom copper layer ids."""

    def __init__(self, board_tris: np.ndarray, outline, shapes, features,
                 outer: dict[str, int]) -> None:
        self.verts: dict[str, np.ndarray] = {}
        self.verts["board"] = flat_vertices(board_tris)
        for side in (TOP, BOTTOM):
            lid = outer.get(side)
            copper = _layer_copper(shapes, lid)
            self.verts[f"bevel:{side}"] = bevel_strips(copper) if copper is not None \
                else np.zeros((0, 8), np.float32)
            silk = features.meshes.get(("silkscreen", side)) if features else None
            self.verts[f"silk:{side}"] = flat_vertices(silk.tris if silk is not None
                                                       else np.zeros((0, 2)))
            openings = (features.mask_openings.get(side) if features is not None
                        and getattr(features, "mask_openings", None) else None)
            bare, laminate = _bare_copper(copper, openings, outline)
            self.verts[f"open:{side}"] = flat_vertices(_tris(laminate))
            self.verts[f"cu:{side}"] = flat_vertices(_tris(bare))
            self.verts[f"cubevel:{side}"] = (bevel_strips(bare) if bare is not None
                                             else np.zeros((0, 8), np.float32))
            holes = (features.holes.get(side) if features is not None
                     and getattr(features, "holes", None) else None)
            self.verts[f"holes:{side}"] = flat_vertices(holes[0].tris if holes
                                                        else np.zeros((0, 2)))
            self.verts[f"tented:{side}"] = flat_vertices(holes[1].tris if holes
                                                         else np.zeros((0, 2)))
        self.outline = outline
        self.walls: dict[float, np.ndarray] = {}

    def wall_verts(self, thickness: float) -> np.ndarray:
        """The board's edge walls for a board *thickness* thick (z from
        -thickness to 0), kept per thickness."""
        key = round(float(thickness), 6)
        if key not in self.walls:
            self.walls = {key: wall_vertices(self.outline, 0.0, -key)}
        return self.walls[key]

    def push(self, viewer, token, thickness: float | None) -> None:
        """Hand the buffers to *viewer* (only those it lacks at *token*)."""
        keys = []
        for name, v in self.verts.items():
            key = ("rl", name)
            keys.append(key)
            if len(v) and not viewer.has_surface_geometry(key, token):
                viewer.set_surface_geometry(key, v, token)
        if thickness is not None:
            key = ("rl", "walls")
            keys.append(key)
            stamp = (token, round(float(thickness), 6))
            if not viewer.has_surface_geometry(key, stamp):
                viewer.set_surface_geometry(key, self.wall_verts(thickness), stamp)
        viewer.retain_surface_geometry(keys)

    def has(self, name: str) -> bool:
        v = self.verts.get(name)
        return v is not None and len(v) > 0

    def draws(self, look: RealisticLook, sides: list[tuple[str, int | None, float]],
              *, three_d: bool) -> list[SurfaceDraw]:
        """The lit draws for the faces *sides*: ``(side, copper buffer key
        (the stackup index) or None, z)`` each; and in 3D the board's solid
        (its two faces and its edge)."""
        mask = _rgba(look.mask_rgb())
        relief = _rgba(look.relief_rgb())
        finish = _rgba(look.finish_rgb())
        gloss, shine = _FINISH_SHINE.get(look.finish, (0.6, 0.9))
        out: list[SurfaceDraw] = []
        for side, _k, z in sides:
            nz = 1.0 if side == TOP else -1.0
            out.append(SurfaceDraw(("rl", "board"), mask, z=z, nz=nz, gloss=0.7, spec=0.45,
                                   base=three_d))
        if three_d:
            out.append(SurfaceDraw(("rl", "walls"), _rgba(_hex(LAMINATE)), gloss=0.15,
                                   spec=0.15, base=True))
        for side, k, z in sides:
            nz = 1.0 if side == TOP else -1.0
            if k is not None:
                out.append(SurfaceDraw(("copper", k), relief, z=z, nz=nz, gloss=0.7, spec=0.5))
            if self.has(f"bevel:{side}"):
                out.append(SurfaceDraw(("rl", f"bevel:{side}"), relief, z=z, nz=nz,
                                       gloss=0.6, spec=0.6))
            if self.has(f"silk:{side}"):
                out.append(SurfaceDraw(("rl", f"silk:{side}"), _rgba(look.silk_rgb()), z=z,
                                       nz=nz, gloss=0.1, spec=0.1))
            if self.has(f"open:{side}"):
                out.append(SurfaceDraw(("rl", f"open:{side}"), _rgba(_hex(LAMINATE)), z=z,
                                       nz=nz, gloss=0.15, spec=0.15))
            if self.has(f"cu:{side}"):
                out.append(SurfaceDraw(("rl", f"cu:{side}"), finish, z=z, nz=nz, metal=True,
                                       gloss=gloss, spec=shine))
            if self.has(f"cubevel:{side}"):
                out.append(SurfaceDraw(("rl", f"cubevel:{side}"), finish, z=z, nz=nz,
                                       metal=True, gloss=gloss, spec=shine))
            if self.has(f"tented:{side}"):
                out.append(SurfaceDraw(("rl", f"tented:{side}"), _rgba(look.tent_rgb()),
                                       z=z, nz=nz, gloss=0.4, spec=0.3))
            if self.has(f"holes:{side}"):
                out.append(SurfaceDraw(("rl", f"holes:{side}"), _rgba(_hex(HOLE)), z=z,
                                       nz=nz, gloss=0.0, spec=0.0))
        return out


def _layer_copper(shapes, layer_id):
    """The copper on *layer_id* (every net's), as one array of polygons."""
    import shapely
    if layer_id is None or not shapes:
        return None
    geoms = [g for (lid, _net), g in shapes.items() if lid == layer_id and g is not None]
    if not geoms:
        return None
    parts = shapely.get_parts(np.asarray(geoms, dtype=object))
    parts = parts[~shapely.is_empty(parts)]
    parts = parts[shapely.get_type_id(parts) == 3]            # polygons
    if not len(parts):
        return None
    return shapely.MultiPolygon(list(parts)) if len(parts) > 1 else parts[0]


def _bare_copper(copper, openings, outline):
    """``(bare copper, bare laminate)``: the copper in the mask openings,
    and the openings on the board where no copper is."""
    import shapely
    if openings is None or openings.is_empty:
        return None, None
    if outline is not None and not outline.is_empty:
        openings = shapely.intersection(openings, outline)
    if openings.is_empty:
        return None, None
    if copper is None:
        return None, openings
    o_parts = shapely.get_parts(openings)
    c_parts = shapely.get_parts(copper)
    tree = shapely.STRtree(o_parts)
    ci, oi = tree.query(c_parts, predicate="intersects")
    if not len(ci):
        return None, openings
    inter = shapely.intersection(c_parts[ci], o_parts[oi])
    inter = inter[~shapely.is_empty(inter)]
    bare = shapely.union_all(inter) if len(inter) else None
    # The laminate is drawn under the bare copper, so the openings themselves
    # serve: no difference to take.
    return bare, openings


def _tris(geom) -> np.ndarray:
    """``(3k, 2)`` triangles filling *geom*'s polygons."""
    import shapely
    if geom is None or geom.is_empty:
        return np.zeros((0, 2))
    polys = [p for p in shapely.get_parts(geom) if p.geom_type == "Polygon" and not p.is_empty]
    if not polys:
        return np.zeros((0, 2))
    t = shapely.get_parts(shapely.constrained_delaunay_triangles(np.asarray(polys, dtype=object)))
    if not len(t):
        return np.zeros((0, 2))
    return shapely.get_coordinates(shapely.get_exterior_ring(t)).reshape(-1, 4, 2)[:, :3, :] \
        .reshape(-1, 2)
