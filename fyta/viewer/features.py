# Copied from FYSA (github.com/anarthrous-eda/FYSA) fysa/viewer/features.py at commit
# 8a00653, adapted for FYTA: the Components row is Component outline, with no swatch
# (FYTA's part outlines are a result, coloured by budget), vias and plated holes come
# from the thermal model's barrels (fyta.thermal.barrels) instead, the board outline is the board view's own, and a
# row has one eye, which follows the Physical layers (FYSA's two: selected signals /
# everywhere). Realistic draws keep pad footprints and group drills by row, side
# and tenting. Texts are geometry in their printed shapes (fyta.viewer.text_geometry),
# not screen labels. AGPL-3.0-or-later; see NOTICE.
"""Board features (the Board Features control): pads, silkscreen, solder mask,
designators, vias, plated and non-plated holes, board outline, copper outline.

No Qt here. Rows follow FYPA's Board Features control (:data:`FEATURE_ROWS`,
from fypa/viewer/overlays.py ``_OVERLAY_LAYERS``): Pads, Overlay (silkscreen)
and Designators split into Top and Bottom; Vias (with a sub-row per via kind
and one for the vias a scenario adds), Plated TH, Non Plated TH and the board
outline are through features. FYTA adds Copper outline: the edges of the
active layer's copper drawn over the results (dense copper turns them into a
dark block when zoomed out, hence a row to hide or fade them), and
Component outline: FYPA's Components row, the parts' hatched outlines, each in
its budget status colour (so the row has no swatch).

This module builds the geometry of the rows the board view does not already
draw - pads, silkscreen, non-plated holes and the texts - as a
:class:`FeatureMesh` per row and side (triangles for the solid style, outline
segments for the wire style). Vias and plated holes are the thermal model's
barrels, drawn by the board view; the board and copper outlines are the board
view's.

Geometry follows FYPA's loader (``_build_overlay_records``): silkscreen is the
tracks and arcs on the overlay layers (Altium 33 / 34), and FYTA adds their
regions and fills (logos, a Gerber silk file) and the free overlay text;
designators are the designator texts. FYTA draws each text in its printed shape
(:mod:`fyta.viewer.text_geometry`: Altium's stroke font or the TrueType face, at
its height, anchored and mirrored as Altium places it), not as a screen label.

FYTA's Solder mask row draws the mask's openings on each side
(:func:`mask_openings`): what is drawn on the mask layer (Altium 37 / 38), and
unless the design's mask came from a mask file (a Gerber's), every pad's and
untented via's opening, its copper grown by its mask expansion. The realistic
board (:mod:`fyta.viewer.realistic`) uses them, with the drilled holes
(:attr:`BoardFeatures.holes`), to tell bare copper from copper under the mask.

A row's visibility is ``None`` (hidden) or :data:`ON` (shown, following the
Physical layers: a Top / Bottom row while that side's copper layer is shown, a
via or hole where it reaches a shown layer; the board outline and non-plated
holes, on no copper layer, whenever on; the copper outline on the active layer
while it is shown; the component outline, the active layer's parts, whenever on).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import shapely
from shapely.geometry.base import BaseGeometry

from fyta.board import Board
from fyta.importers.altium.extract import RawPad

TOP = "top"
BOTTOM = "bottom"
BOTH = "both"

#: Visibility: shown (following the Physical layers). Projects saved with the
#: earlier two eyes hold "layers" or "all", both read as shown.
ON = "on"
LEGACY_ON = frozenset({"layers", "all"})

#: (key, label, has Top / Bottom sides) - FYPA's Board Features rows, with
#: Components as Component outline (last: FYTA's part outlines carry the
#: budget colours, in the key, rather than the row's).
FEATURE_ROWS: list[tuple[str, str, bool]] = [
    ("pads", "Pads", True),
    ("silkscreen", "Overlay", True),
    ("soldermask", "Solder mask", True),
    ("designators", "Designators", True),
    ("vias", "Vias", False),
    ("pths", "Plated TH", False),
    ("npth", "Non Plated TH", False),
    ("board_outline", "Board outline", False),
    ("copper_outline", "Copper outline", False),
    ("component_outline", "Component outline", False),
]
#: Rows with no wire / solid choice (lines: the outlines, via rings and tubes).
NO_FILL_ROWS = frozenset({"board_outline", "copper_outline", "component_outline", "vias",
                          "pths", "designators"})
#: Rows with no colour swatch: the part outlines take their budget status
#: colours (the key's), not one of the row's.
NO_COLOUR_ROWS = frozenset({"component_outline"})
#: Rows drawn from the thermal model's barrels (by the board view).
BARREL_ROWS = frozenset({"vias", "pths"})

#: The Vias row's sub-row for the vias a scenario adds (with the via kinds').
ADDED = "added"
ADDED_LABEL = "Added by scenario"

# FYPA's default colours (fypa/viewer/overlays.py), RGB 0..1, but for the
# vias, the board outline and the vias a scenario adds, which keep FYTA's
# colours: FYPA's orange vias sit inside the thermal ramp (#ff7a1a) and
# would vanish over the hot copper.
DEFAULT_COLOURS: dict[str, tuple[float, float, float]] = {
    "silkscreen": (1.00, 1.00, 0.00),
    # FYTA: Altium's Top / Bottom Solder colours.
    "soldermask": (0.50, 0.00, 0.50),
    "pads": (1.00, 0.82, 0.29),
    "designators": (1.00, 1.00, 1.00),
    "vias": (0xD7 / 255, 0xDB / 255, 0xE2 / 255),
    "pths": (0xB8 / 255, 0xB8 / 255, 0xB8 / 255),
    "npth": (0.00, 0x91 / 255, 0x90 / 255),
    "board_outline": (0xE6 / 255, 0xE6 / 255, 0xE6 / 255),
    # The active layer's copper edges, in every view: near-black, as they
    # were over the results before the row.
    "copper_outline": (0.08, 0.08, 0.08),
    # Unused (no swatch): each part's outline is in its status colour.
    "component_outline": (0x9A / 255, 0xA0 / 255, 0xA6 / 255),
}
DEFAULT_BOTTOM_COLOURS: dict[str, tuple[float, float, float]] = {
    "silkscreen": (0.50, 0.50, 0.00),
    "soldermask": (1.00, 0.00, 1.00),
    "pads": (0xB0 / 255, 0x89 / 255, 0x16 / 255),
    "designators": (0xC0 / 255, 0xC0 / 255, 0xC0 / 255),
}
DEFAULT_ADDED_COLOUR: tuple[float, float, float] = (1.00, 0x8A / 255, 0xD8 / 255)
#: Rows that start in wire style (none: FYPA's was Components).
WIRE_BY_DEFAULT: frozenset[str] = frozenset()
#: Rows shown when a design opens: the vias, holes and outlines as before.
DEFAULT_VISIBLE: dict[str, str] = {"vias": ON, "pths": ON, "board_outline": ON,
                                   "copper_outline": ON, "component_outline": ON}

TOP_OVERLAY_LAYER_ID = 33
BOTTOM_OVERLAY_LAYER_ID = 34
MULTI_LAYER_ID = 74
TOP_SOLDER_LAYER_ID = 37
BOTTOM_SOLDER_LAYER_ID = 38
_SILK_MIN_WIDTH_MM = 0.05
#: A row with at least this many shapes is triangulated in threads.
_THREADED_MESH_MIN = 256
_CIRCLE_SEGS = 24


@dataclass
class FeatureMesh:
    """One feature on one side: ``tris`` (3k, 2) vertex triples for the solid
    style, ``edges`` (2m, 2) segment ends for the wire style."""
    key: str
    side: str
    tris: np.ndarray = field(default_factory=lambda: np.zeros((0, 2), np.float32))
    edges: np.ndarray = field(default_factory=lambda: np.zeros((0, 2), np.float32))
    n_items: int = 0


@dataclass
class TextRecord:
    key: str               # "designators" | "silkscreen"
    side: str
    text: str
    x: float
    y: float
    height_mm: float
    rotation_deg: float
    mirrored: bool


@dataclass
class BoardFeatures:
    #: ``(key, side)`` -> mesh, for pads, silkscreen, soldermask (TOP / BOTTOM)
    #: and npth (BOTH).
    meshes: dict[tuple[str, str], FeatureMesh]
    texts: list[TextRecord]
    #: FYTA: the solder mask's openings on each side (TOP / BOTTOM), one
    #: geometry each (empty when the side has none).
    mask_openings: dict[str, BaseGeometry] = field(default_factory=dict)
    #: The surface finish can extend beyond pads, e.g. over a track or a via.
    pad_shapes: dict[str, list[BaseGeometry]] = field(default_factory=dict)
    via_counts: dict[str, int] = field(default_factory=dict)
    #: (face, row, via kind or "", tented) keeps the drill controls independent.
    drills: dict[tuple[str, str, str, bool], FeatureMesh] = field(default_factory=dict)

    @property
    def holes(self) -> dict[str, tuple[FeatureMesh, FeatureMesh]]:
        """All open and tented drills on each face, irrespective of row."""
        def group(side: str, tented: bool) -> FeatureMesh:
            meshes = [mesh for (face, _, _, covered), mesh in self.drills.items()
                      if face == side and covered == tented]
            if not meshes:
                return FeatureMesh("holes", side)
            return FeatureMesh("holes", side, np.concatenate([m.tris for m in meshes]),
                               np.concatenate([m.edges for m in meshes]),
                               sum(m.n_items for m in meshes))

        return {side: (group(side, False), group(side, True)) for side in (TOP, BOTTOM)}

    def has(self, key: str) -> bool:
        """Whether the board has anything for the row *key* (of the rows built here)."""
        return (any(m.n_items for (k, _s), m in self.meshes.items() if k == key)
                or any(t.key == key for t in self.texts))


@dataclass(frozen=True)
class FeatureStyle:
    """How one row (or one side of a split row, or one via kind) is drawn."""
    vis: str | None
    rgb: tuple[float, float, float]
    alpha: float = 1.0
    solid: bool = True


def default_styles() -> dict[tuple[str, str], FeatureStyle]:
    """Every row's style as a design opens with no saved state (what
    :meth:`fyta.viewer.features_panel.FeaturesPanel.styles` gives then, but
    for rows the board has nothing for)."""
    from fyta.viewer.fypa_copies.via_kinds import BOARD_VIA_KINDS

    out: dict[tuple[str, str], FeatureStyle] = {}
    for key, _label, sides in FEATURE_ROWS:
        vis = DEFAULT_VISIBLE.get(key)
        solid = key in NO_FILL_ROWS or key not in WIRE_BY_DEFAULT
        if sides:
            out[(key, TOP)] = FeatureStyle(vis, DEFAULT_COLOURS[key], 1.0, solid)
            out[(key, BOTTOM)] = FeatureStyle(
                vis, DEFAULT_BOTTOM_COLOURS.get(key, DEFAULT_COLOURS[key]), 1.0, solid)
        elif key == "vias":
            for kind in BOARD_VIA_KINDS:
                out[(key, kind)] = FeatureStyle(vis, DEFAULT_COLOURS[key])
            out[(key, ADDED)] = FeatureStyle(vis, DEFAULT_ADDED_COLOUR)
        else:
            out[(key, "")] = FeatureStyle(vis, DEFAULT_COLOURS[key], 1.0, solid)
    return out


def _mesh_from(key: str, side: str, geoms: list[BaseGeometry]) -> FeatureMesh:
    if len(geoms) >= _THREADED_MESH_MIN:
        # GEOS releases the GIL, so a dense board's thousands of pads and
        # printed texts triangulate in parallel (map keeps their order).
        import os
        from concurrent.futures import ThreadPoolExecutor

        with ThreadPoolExecutor(min(16, os.cpu_count() or 1)) as pool:
            tri_parts = list(pool.map(_tris, geoms, chunksize=64))
            edge_parts = list(pool.map(_edges, geoms, chunksize=64))
    else:
        tri_parts = [_tris(g) for g in geoms]
        edge_parts = [_edges(g) for g in geoms]
    tris = [t for t in tri_parts if len(t)]
    edges = [e for e in edge_parts if len(e)]
    return FeatureMesh(
        key=key, side=side,
        tris=np.concatenate(tris).astype(np.float32) if tris else np.zeros((0, 2), np.float32),
        edges=(np.concatenate(edges).astype(np.float32) if edges
               else np.zeros((0, 2), np.float32)),
        n_items=len(geoms))


def _tris(g: BaseGeometry) -> np.ndarray:
    if g.is_empty:
        return np.zeros((0, 2))
    t = shapely.get_parts(shapely.constrained_delaunay_triangles(g))
    if len(t) == 0:
        return np.zeros((0, 2))
    return shapely.get_coordinates(shapely.get_exterior_ring(t)).reshape(-1, 4, 2)[:, :3, :] \
        .reshape(-1, 2)


def _edges(g: BaseGeometry) -> np.ndarray:
    from fyta.copper import outline_segments
    return outline_segments(g)


def pad_polygon(p: RawPad) -> BaseGeometry:
    """A pad's outline: round (circle or obround), rectangle (with its corner
    radius), or octagon; rotated to the pad's angle. A custom pad's is its
    own: the size it is stored with is only its anchor's."""
    import shapely.affinity

    if p.custom_outlines:
        from fyta.geometry.altium_geometry import _pad_polygon
        own = _pad_polygon(p)
        if own is not None and not own.is_empty:
            return own
    w, h = max(p.width_mm, 1e-4), max(p.height_mm, 1e-4)
    cx, cy = p.center.x, p.center.y
    if p.shape == 1:                          # round / obround
        if abs(w - h) < 1e-6:
            g = shapely.Point(0, 0).buffer(w / 2, quad_segs=6)
        else:
            r = min(w, h) / 2
            dx, dy = (w / 2 - r, 0.0) if w > h else (0.0, h / 2 - r)
            g = shapely.LineString([(-dx, -dy), (dx, dy)]).buffer(r, quad_segs=6)
    elif p.shape == 3:                        # octagonal
        c = min(w, h) / 4
        g = shapely.Polygon([(-w / 2 + c, -h / 2), (w / 2 - c, -h / 2), (w / 2, -h / 2 + c),
                             (w / 2, h / 2 - c), (w / 2 - c, h / 2), (-w / 2 + c, h / 2),
                             (-w / 2, h / 2 - c), (-w / 2, -h / 2 + c)])
    else:
        r = min(w, h) / 2 * max(0, min(100, p.corner_radius_pct)) / 100.0
        g = shapely.box(-w / 2 + r, -h / 2 + r, w / 2 - r, h / 2 - r)
        g = g.buffer(r, quad_segs=4) if r > 0 else shapely.box(-w / 2, -h / 2, w / 2, h / 2)
    if p.rotation_deg:
        a = math.radians(p.rotation_deg)
        ca, sa = math.cos(a), math.sin(a)
        g = shapely.affinity.affine_transform(g, [ca, -sa, sa, ca, 0, 0])
    return shapely.affinity.translate(g, cx, cy)


def _circle(x: float, y: float, d: float) -> BaseGeometry:
    return shapely.Point(x, y).buffer(max(d, 1e-4) / 2, quad_segs=_CIRCLE_SEGS // 4)


def _pad_sides(p: RawPad, top_id: int, bottom_id: int) -> list[str]:
    if p.layer_id == MULTI_LAYER_ID or p.is_through_hole:
        return [TOP, BOTTOM]
    if p.layer_id == top_id:
        return [TOP]
    if p.layer_id == bottom_id:
        return [BOTTOM]
    return []


def _arc_line(a) -> BaseGeometry:
    sweep = (a.end_angle_deg - a.start_angle_deg) % 360.0 or 360.0
    n = max(4, int(sweep / 10))
    pts = [(a.center.x + a.radius_mm * math.cos(math.radians(a.start_angle_deg
                                                             + sweep * i / n)),
            a.center.y + a.radius_mm * math.sin(math.radians(a.start_angle_deg
                                                             + sweep * i / n)))
           for i in range(n + 1)]
    return shapely.LineString(pts)


def build_features(board: Board) -> BoardFeatures:
    x = board.extract
    cu = [c.layer_id for c in board.stackup.copper]
    top_id, bottom_id = (cu[0], cu[-1]) if cu else (1, 32)

    meshes: dict[tuple[str, str], FeatureMesh] = {}

    # Pads, per side.
    pads: dict[str, list[BaseGeometry]] = {TOP: [], BOTTOM: []}
    for p in x.pads:
        sides = _pad_sides(p, top_id, bottom_id)
        if not sides:
            continue
        poly = pad_polygon(p)
        for side in sides:
            pads[side].append(poly)
    for side, g in pads.items():
        meshes[("pads", side)] = _mesh_from("pads", side, g)

    # Silkscreen: overlay-layer tracks and arcs.
    silk: dict[str, list[BaseGeometry]] = {TOP: [], BOTTOM: []}
    for t in x.tracks:
        if t.layer_id in (TOP_OVERLAY_LAYER_ID, BOTTOM_OVERLAY_LAYER_ID):
            side = TOP if t.layer_id == TOP_OVERLAY_LAYER_ID else BOTTOM
            silk[side].append(shapely.LineString([(t.a.x, t.a.y), (t.b.x, t.b.y)])
                              .buffer(max(t.width_mm, _SILK_MIN_WIDTH_MM) / 2, quad_segs=2))
    for a in x.arcs:
        if a.layer_id in (TOP_OVERLAY_LAYER_ID, BOTTOM_OVERLAY_LAYER_ID):
            side = TOP if a.layer_id == TOP_OVERLAY_LAYER_ID else BOTTOM
            silk[side].append(_arc_line(a).buffer(max(a.width_mm, _SILK_MIN_WIDTH_MM) / 2,
                                                  quad_segs=2))
    # FYTA: the overlay layers' regions and fills too (logos, a Gerber silk file).
    for side, g in silk.items():
        g.extend(_layer_areas(x, TOP_OVERLAY_LAYER_ID if side == TOP
                              else BOTTOM_OVERLAY_LAYER_ID))

    # Texts, as printed: free overlay text is part of the Overlay row's
    # geometry, the designators are their own row's.
    texts, shapes = _texts(board)
    des: dict[str, list[BaseGeometry]] = {TOP: [], BOTTOM: []}
    for rec, g in zip(texts, shapes, strict=True):
        if g is not None and not g.is_empty:
            (silk if rec.key == "silkscreen" else des)[rec.side].append(g)
    for side in (TOP, BOTTOM):
        meshes[("silkscreen", side)] = _mesh_from("silkscreen", side, silk[side])
        meshes[("designators", side)] = _mesh_from("designators", side, des[side])

    # FYTA: the solder mask's openings, and the drilled holes each side shows.
    openings = mask_openings(board)
    for side, g in openings.items():
        meshes[("soldermask", side)] = _mesh_from(
            "soldermask", side, [q for q in shapely.get_parts(g) if not q.is_empty])
    drills, via_counts = _holes(x, top_id, bottom_id, cu)

    # Non-plated holes: unplated pad drills and the free mounting holes.
    npth: list[BaseGeometry] = []
    for p in x.pads:
        if p.hole_mm > 0 and not p.is_plated:
            npth.append(_circle(p.center.x, p.center.y, p.hole_mm))
    for h in getattr(x, "npth_holes", ()) or ():
        npth.append(_circle(h.center.x, h.center.y, h.diameter_mm))
    meshes[("npth", BOTH)] = _mesh_from("npth", BOTH, npth)
    return BoardFeatures(meshes=meshes, texts=texts, mask_openings=openings,
                         pad_shapes=pads, drills=drills, via_counts=via_counts)


def _texts(board: Board) -> tuple[list[TextRecord], list[BaseGeometry | None]]:
    """The designators and the free overlay text, with each one's printed
    shape (:mod:`fyta.viewer.text_geometry`). KiCad anchors a text at its
    middle, Altium at its corner."""
    from fyta.importers.design_source import KICAD
    from fyta.viewer.text_geometry import text_shape

    centred = board.kind == KICAD
    texts: list[TextRecord] = []
    shapes: list[BaseGeometry | None] = []
    for t in getattr(board.extract, "texts", ()) or ():
        if not t.text:
            continue
        if t.is_designator:
            key = "designators"
            side = (BOTTOM if t.layer_id == BOTTOM_OVERLAY_LAYER_ID
                    or (t.layer_id != TOP_OVERLAY_LAYER_ID and t.is_mirrored) else TOP)
        elif (t.layer_id in (TOP_OVERLAY_LAYER_ID, BOTTOM_OVERLAY_LAYER_ID)
              and not t.is_comment and not t.text.startswith(".")):
            key = "silkscreen"
            side = TOP if t.layer_id == TOP_OVERLAY_LAYER_ID else BOTTOM
        else:
            continue
        texts.append(TextRecord(key, side, t.text, t.center.x, t.center.y,
                                t.height_mm, t.rotation_deg, t.is_mirrored))
        shapes.append(text_shape(t, centred=centred))
    return texts, shapes


def _layer_areas(x, layer_id: int) -> list[BaseGeometry]:
    """FYTA: the regions, shape-based regions and fills drawn on *layer_id*
    (a silkscreen or mask layer) as shapes, and its tracks and arcs."""
    from fyta.geometry.altium_geometry import (
        _arc_polygon,
        _fill_polygon,
        _region_polygon,
        _shape_based_region_polygon,
        _track_polygon,
    )
    out: list[BaseGeometry] = []
    for r in getattr(x, "regions", ()) or ():
        if r.layer_id == layer_id and not r.is_keepout and len(r.outline) >= 3:
            out.append(_region_polygon(r))
    for r in getattr(x, "shape_based_regions", ()) or ():
        if r.layer_id == layer_id and not r.is_keepout and len(r.outline) >= 3:
            out.append(_shape_based_region_polygon(r))
    for f in getattr(x, "fills", ()) or ():
        if f.layer_id == layer_id and not f.is_keepout:
            fill = _fill_polygon(f)
            if fill is not None:
                out.append(fill)
    if layer_id in (TOP_SOLDER_LAYER_ID, BOTTOM_SOLDER_LAYER_ID):
        # The overlay's tracks and arcs are taken above (at a least width).
        for t in x.tracks:
            if t.layer_id == layer_id and not t.is_keepout and t.width_mm > 0:
                out.append(_track_polygon(t))
        for a in x.arcs:
            if a.layer_id == layer_id and not a.is_keepout and a.width_mm > 0:
                out.append(_arc_polygon(a))
    return [g for g in out if g is not None and not g.is_empty]


def _grown(g: BaseGeometry, by: float) -> BaseGeometry:
    return g.buffer(by, quad_segs=4, join_style="mitre", mitre_limit=1.5) if by else g


def mask_openings(board: Board) -> dict[str, BaseGeometry]:
    """FYTA: the solder mask's openings on each side: what is drawn on the
    side's mask layer, and (unless the design's mask came from a mask file,
    :attr:`~fyta.importers.altium.extract.ExtractedProject.mask_from_layer`)
    every pad open there and every untented via reaching the side, grown by
    its mask expansion."""
    x = board.extract
    cu = [c.layer_id for c in board.stackup.copper]
    top_id, bottom_id = (cu[0], cu[-1]) if cu else (1, 32)
    exact = set(getattr(x, "mask_from_layer", ()) or ())
    out: dict[str, BaseGeometry] = {}
    for side, mask_id, sname in ((TOP, TOP_SOLDER_LAYER_ID, "top"),
                                 (BOTTOM, BOTTOM_SOLDER_LAYER_ID, "bottom")):
        geoms = _layer_areas(x, mask_id)
        if sname not in exact:
            attr = "mask_open_top" if side == TOP else "mask_open_bottom"
            for p in x.pads:
                if side in _pad_sides(p, top_id, bottom_id) and getattr(p, attr, True):
                    geoms.append(_grown(pad_polygon(p),
                                        float(getattr(p, "mask_expansion_mm", 0.0) or 0.0)))
            outer = top_id if side == TOP else bottom_id
            for v in x.vias:
                if (getattr(v, attr, False) and outer in (v.layer_start, v.layer_end)
                        and v.diameter_mm > 0):
                    exp = float(getattr(v, "mask_expansion_mm", 0.0) or 0.0)
                    geoms.append(_circle(v.center.x, v.center.y, v.diameter_mm + 2 * exp))
        geoms = [g for g in geoms if not g.is_empty]
        out[side] = (shapely.union_all(geoms) if geoms
                     else shapely.geometry.GeometryCollection())
    return out


def _holes(x, top_id: int, bottom_id: int, layers: list[int]
           ) -> tuple[dict[tuple[str, str, str, bool], FeatureMesh], dict[str, int]]:
    """Only surface-reaching drills are visible on the manufactured board."""
    from fyta.viewer.fypa_copies.via_kinds import classify_via, via_layer_span

    found: dict[tuple[str, str, str, bool], list[BaseGeometry]] = {}
    counts: dict[str, int] = {}
    for side, outer, attr in ((TOP, top_id, "mask_open_top"),
                              (BOTTOM, bottom_id, "mask_open_bottom")):
        for v in x.vias:
            if v.hole_diameter_mm > 0 and outer in (v.layer_start, v.layer_end):
                span = via_layer_span(v.layer_start, v.layer_end, layers)
                kind = classify_via(v.layer_start, v.layer_end, span, layers, v.hole_diameter_mm)
                if side == TOP or top_id not in (v.layer_start, v.layer_end):
                    counts[kind] = counts.get(kind, 0) + 1
                key = (side, "vias", kind, not getattr(v, attr, False))
                found.setdefault(key, []).append(_circle(v.center.x, v.center.y, v.hole_diameter_mm))
        for p in x.pads:
            if p.hole_mm > 0:
                hole = _circle(p.center.x, p.center.y, p.hole_mm)
                if p.hole_shape == 2 and p.slot_length_mm > p.hole_mm:
                    import shapely.affinity
                    half = (p.slot_length_mm - p.hole_mm) / 2
                    a = math.radians(p.rotation_deg + p.slot_rotation_deg)
                    hole = shapely.LineString(
                        [(p.center.x - half * math.cos(a), p.center.y - half * math.sin(a)),
                         (p.center.x + half * math.cos(a), p.center.y + half * math.sin(a))]
                    ).buffer(p.hole_mm / 2, quad_segs=6)
                row = "pths" if p.is_plated else "npth"
                covered = bool(p.is_plated and not getattr(p, attr, True))
                found.setdefault((side, row, "", covered), []).append(hole)
        for h in getattr(x, "npth_holes", ()) or ():
            found.setdefault((side, "npth", "", False), []).append(
                _circle(h.center.x, h.center.y, h.diameter_mm))
    return {key: _mesh_from(key[1], key[0], g) for key, g in found.items()}, counts


# --- cache (as the copper cache; building a large board's features takes seconds) --

FEATURES_CACHE_NAME = "features.pkl"


def load_or_build_features(board: Board, cache_dir, read_cache: bool = True) -> BoardFeatures:
    """:func:`build_features`, through a pickle cache in *cache_dir* (``None``
    disables it) keyed on the copper cache's fingerprint, this file and text_geometry."""
    import hashlib
    import logging
    import pickle
    from pathlib import Path

    from fyta.copper import _copper_fingerprint

    log = logging.getLogger(__name__)
    fp = _copper_fingerprint(board) if cache_dir is not None else None
    if fp is not None:
        try:
            # The texts' shapes come from text_geometry, so it keys the cache too.
            code = hashlib.sha1(Path(__file__).read_bytes() + Path(__file__).with_name(
                "text_geometry.py").read_bytes()).hexdigest()
        except OSError:          # frozen build: the release version stands in
            from fyta import __version__
            code = __version__
        fp = dict(fp, features=code)
    path = Path(cache_dir) / FEATURES_CACHE_NAME if cache_dir is not None else None
    if read_cache and fp is not None and path is not None and path.is_file():
        try:
            with open(path, "rb") as f:
                if pickle.load(f) == fp:
                    got = pickle.load(f)
                    if isinstance(got, BoardFeatures):
                        return got
        except Exception as e:  # noqa: BLE001 - a bad cache is rebuilt
            log.warning("Features cache at %s couldn't be read (%s); rebuilding.", path, e)
    feats = build_features(board)
    if fp is not None and path is not None:
        tmp = path.with_name(path.name + ".tmp")
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            with open(tmp, "wb") as f:
                pickle.dump(fp, f, protocol=pickle.HIGHEST_PROTOCOL)
                pickle.dump(feats, f, protocol=pickle.HIGHEST_PROTOCOL)
            tmp.replace(path)
        except Exception as e:  # noqa: BLE001
            log.warning("Couldn't write the features cache (%s); ignoring.", e)
            try:
                tmp.unlink()
            except OSError:
                pass
    return feats
