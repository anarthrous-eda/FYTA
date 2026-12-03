"""Build the board's :class:`~heta.thermal.fem.ThermalModel` from a design.

Inputs: the imported :class:`~heta.board.Board`, its per-(layer, net)
copper shapes (:class:`heta.copper.BoardCopper` ``.shapes``, built by
FYPA's geometry code), the resolved parts (:mod:`heta.parts`) and the
settings (:class:`heta.settings.ThermalSettings`).

* **Outline:** the board outline less its board cut-outs.
* **Layers:** each copper layer's copper is the union of all its nets (all
  copper spreads heat). Each dielectric ply is split half-and-half between
  the copper layers either side; a soldermask (or anything outside the outer
  copper) goes wholly to its outer layer.
* **Materials:** each ply's material is the one chosen for it
  (``ply_materials``), else the settings' default dielectric (soldermask
  plies: :data:`~heta.thermal.materials.DEFAULT_SOLDERMASK`).
* **Barrels:** every via and plated through-hole, a tube of the settings'
  plating thickness inside the drilled hole, between the layers it spans.
* **Parts:** a dissipating part's power goes to the board under its pads on
  its mounting side; with theta_JC and theta_JB it is a two-resistor model
  whose case top covers the board under its body (from the package's body
  size, centred on the pads, else the pads' extent).
* **Exposed pads:** a package with a theta_JC(bottom) whose footprint has an
  exposed pad (one pad at least :data:`EP_AREA_RATIO` times the area of any
  other) can join its junction to that pad's copper through theta_JC(bottom)
  instead of to all its pads through theta_JB
  (:attr:`~heta.settings.ThermalSettings.exposed_pad_path`).
* **Edits** (:class:`ModelEdits`, from a scenario): extra plated vias through
  the whole board, and copper layers made solid copper over the board.
* **Faces:** horizontal boards have a hot-face-up top and hot-face-down
  bottom with L = area / perimeter; vertical boards use Churchill-Chu with
  the outline's height (y extent) as L.
"""
from __future__ import annotations

import logging
import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field

import numpy as np
import shapely
from shapely.geometry.base import BaseGeometry

from heta.bodies import BodyShape
from heta.importers.altium.extract import STACK_PLY_COPPER, STACK_PLY_SOLDERMASK
from heta.parts import ResolvedPart
from heta.placed import is_placed
from heta.settings import ThermalSettings
from heta.thermal import materials as mt
from heta.thermal.convection import FACE_DOWN, FACE_UP, FACE_VERTICAL
from heta.thermal.fem import (
    BOARD_PATH_EP,
    MIN_GAP_MM,
    OPEN_GAP_MM,
    Barrel,
    Face,
    PartBody,
    PartThermal,
    SheetLayer,
    ThermalModel,
)
from heta.thermal.mesh import build_mesh

log = logging.getLogger(__name__)

#: Altium's multi-layer pad layer id (through-hole pads).
MULTI_LAYER_ID = 74
#: A pad is a part's exposed pad when its area is at least this many times
#: every other pad's. (A heuristic: an exposed pad or tab is several times a lead's
#: pad, a QFN's thermal pad ten times or more.)
EP_AREA_RATIO = 2.5
#: Label of a barrel a scenario added.
SCENARIO_VIA = "scenario via"


@dataclass
class ModelEdits:
    """Changes a scenario makes to the board before it is meshed.

    ``vias``: ``(x_mm, y_mm, drill_mm)`` of extra plated vias through every
    layer (their pads' copper is not added: on a pad or a pour it is there
    already). ``filled_layer_ids``: copper layers made solid copper over the
    whole board."""
    vias: list[tuple[float, float, float]] = field(default_factory=list)
    filled_layer_ids: set[int] = field(default_factory=set)


@dataclass
class BuildInfo:
    """What the build used, for the Checklist and the report."""
    materials: dict[str, str] = field(default_factory=dict)      # ply -> material
    assumed_plies: list[str] = field(default_factory=list)
    n_barrels: int = 0
    parts_modelled: list[str] = field(default_factory=list)
    parts_two_resistor: list[str] = field(default_factory=list)
    parts_unplaced: list[str] = field(default_factory=list)
    #: Parts joined to the board through their exposed pad (theta_JC bottom).
    parts_exposed_pad: list[str] = field(default_factory=list)
    #: Parts whose heat is spread over their body less a margin (the user's
    #: heat area), and parts with no pads on the mesh, spread over their body.
    parts_heat_area: list[str] = field(default_factory=list)
    parts_no_pads: list[str] = field(default_factory=list)
    #: Parts given a margin but with a two-resistor model: θJB is measured
    #: through the leads, balls or exposed pad, so their heat stays there.
    parts_margin_ignored: list[str] = field(default_factory=list)
    n_scenario_vias: int = 0
    face_length_m: float = 0.0
    notes: list[str] = field(default_factory=list)
    #: Part bodies modelled: designator -> where the body came from.
    bodies: dict[str, str] = field(default_factory=dict)
    #: Bodies on an assumed gap (no standoff known), with no height (top
    #: only), and standing clear of the board (open underside).
    bodies_gap_assumed: list[str] = field(default_factory=list)
    bodies_no_height: list[str] = field(default_factory=list)
    bodies_open: list[str] = field(default_factory=list)


def board_outline(board) -> BaseGeometry:
    """The board as a polygon: its outline less board cut-outs."""
    from heta.geometry.altium_geometry import _region_polygon, _shape_based_region_polygon

    pts = [(p.x, p.y) for p in board.extract.board_outline]
    if len(pts) < 3:
        raise ValueError("the design has no board outline")
    poly = shapely.make_valid(shapely.Polygon(pts))
    cuts = []
    for r in board.extract.regions:
        if getattr(r, "is_board_cutout", False) and len(r.outline) >= 3:
            g = _region_polygon(r)
            if g is not None and not g.is_empty:
                cuts.append(g)
    for r in board.extract.shape_based_regions:
        if getattr(r, "is_board_cutout", False) and len(r.outline) >= 3:
            g = _shape_based_region_polygon(r)
            if g is not None and not g.is_empty:
                cuts.append(g)
    if cuts:
        poly = poly.difference(shapely.union_all(cuts))
    return poly


def layer_copper(shapes: Mapping[tuple[int, str], BaseGeometry],
                 layer_ids: list[int]) -> list[BaseGeometry]:
    """All nets' copper on each layer, unioned."""
    out = []
    for lid in layer_ids:
        parts = [g for (l_, _n), g in shapes.items() if l_ == lid and g is not None
                 and not g.is_empty]
        out.append(shapely.union_all(parts, grid_size=1e-4) if parts else shapely.Polygon())
    return out


def ply_material(ply, settings: ThermalSettings, ply_materials: Mapping[str, str]
                 ) -> tuple[mt.Dielectric, bool]:
    """``(material, assumed)`` of a dielectric or soldermask ply."""
    lib = mt.dielectrics()
    chosen = ply_materials.get(ply.name)
    if chosen in lib:
        return lib[chosen], False
    if ply.kind == STACK_PLY_SOLDERMASK:
        return lib[mt.DEFAULT_SOLDERMASK], True
    return lib.get(settings.dielectric, lib[mt.DEFAULT_DIELECTRIC]), True


def _stack(board, settings: ThermalSettings, ply_materials: Mapping[str, str],
           info: BuildInfo) -> tuple[list[SheetLayer], list[float], list[float]]:
    st = board.stackup
    cu = mt.conductors()[settings.conductor]
    plies = list(st.plies)
    cu_idx = [i for i, p in enumerate(plies) if p.kind == STACK_PLY_COPPER]
    n = len(cu_idx)
    kt = [0.0] * n
    r_between = [0.0] * max(n - 1, 0)
    for i, p in enumerate(plies):
        if p.kind == STACK_PLY_COPPER:
            continue
        mat, assumed = ply_material(p, settings, ply_materials)
        info.materials[p.name] = mat.name
        if assumed:
            info.assumed_plies.append(p.name)
        t = p.thickness_mm
        above = [k for k, ci in enumerate(cu_idx) if ci < i]
        below = [k for k, ci in enumerate(cu_idx) if ci > i]
        if above and below:
            a, b = above[-1], below[0]
            kt[a] += 0.5 * mat.k_xy * t * 1e-3
            kt[b] += 0.5 * mat.k_xy * t * 1e-3
            r_between[a] += t * 1e-3 / mat.k_z
        elif below:
            kt[below[0]] += mat.k_xy * t * 1e-3
        elif above:
            kt[above[-1]] += mat.k_xy * t * 1e-3
    layers = []
    for k, ci in enumerate(cu_idx):
        p = plies[ci]
        layers.append(SheetLayer(name=st.copper[k].name, layer_id=p.layer_id,
                                 copper_t_mm=p.thickness_mm, k_copper=cu.k,
                                 laminate_kt=kt[k]))
    pitch = []
    for k in range(n - 1):
        a, b = plies[cu_idx[k]], plies[cu_idx[k + 1]]
        r_between[k] += 0.5 * (a.thickness_mm + b.thickness_mm) * 1e-3 / cu.k
        pitch.append((b.z_top_mm + 0.5 * b.thickness_mm) - (a.z_top_mm + 0.5 * a.thickness_mm))
    return layers, r_between, pitch


def _barrel_area(hole_mm: float, plating_mm: float) -> float:
    r = 0.5 * hole_mm
    ri = max(r - plating_mm, 0.0)
    return math.pi * (r * r - ri * ri)


def _barrels(board, layer_ids: list[int], settings: ThermalSettings
             ) -> list[tuple[float, float, int, int, float, str]]:
    """``(x, y, top index, bottom index, wall area mm^2, label)`` of each
    plated barrel."""
    if not settings.include_vias:
        return []
    index = {lid: i for i, lid in enumerate(layer_ids)}
    out = []
    for v in board.extract.vias:
        a, b = index.get(v.layer_start), index.get(v.layer_end)
        if a is None or b is None or v.hole_diameter_mm <= 0:
            continue
        a, b = min(a, b), max(a, b)
        if b > a:
            out.append((v.center.x, v.center.y, a, b,
                        _barrel_area(v.hole_diameter_mm, settings.via_plating_mm), "via"))
    for p in board.extract.pads:
        if p.is_through_hole and getattr(p, "is_plated", True) and p.hole_mm > 0:
            out.append((p.center.x, p.center.y, 0, len(layer_ids) - 1,
                        _barrel_area(p.hole_mm, settings.via_plating_mm), "pad"))
    return out


def _mount_index(side: str, n_layers: int) -> int:
    return n_layers - 1 if str(side).upper().startswith("BOT") else 0


def _part_geometry(board, comp_index: int, mount_lid: int,
                   body_mm: tuple[float, float] | None
                   ) -> tuple[BaseGeometry, BaseGeometry]:
    """``(pads, body)`` polygons of a part on its mounting layer."""
    pads, body, _ep = part_shapes(board, comp_index, mount_lid, body_mm)
    return pads, body


def heat_region(body: BaseGeometry, margin_mm: float) -> BaseGeometry | None:
    """The heat area: the body inset by *margin_mm* on every side (a 10 x 10
    mm body with a 2 mm margin: the central 6 x 6 mm; square corners), or
    None when the margin leaves nothing."""
    if body.is_empty:
        return None
    if margin_mm <= 0:
        return body
    inner = body.buffer(-margin_mm, join_style="mitre")
    return None if inner.is_empty or inner.area <= 0 else inner


def area_weights(mesh, region: BaseGeometry) -> tuple[np.ndarray, np.ndarray] | None:
    """``(nodes, weights)`` spreading heat evenly over *region*: each
    triangle takes the share of the region it overlaps, a third to each
    corner. Exact whether or not the mesh follows the region's edges;
    None when the region misses the mesh."""
    if region.is_empty:
        return None
    x0, y0, x1, y1 = region.bounds
    corners = mesh.xy[mesh.tris]                                 # (n, 3, 2)
    lo, hi = corners.min(axis=1), corners.max(axis=1)
    cand = np.nonzero((hi[:, 0] >= x0) & (lo[:, 0] <= x1)
                      & (hi[:, 1] >= y0) & (lo[:, 1] <= y1))[0]
    if not len(cand):
        return None
    rings = np.concatenate([corners[cand], corners[cand][:, :1]], axis=1)
    polys = shapely.polygons(rings)
    share = shapely.area(shapely.intersection(polys, region))
    keep = share > 0
    if not keep.any():
        return None
    w = np.zeros(mesh.n_nodes)
    for k in range(3):
        np.add.at(w, mesh.tris[cand[keep], k], share[keep] / 3.0)
    nz = np.nonzero(w)[0]
    return nz, w[nz] / w[nz].sum()


def part_shapes(board, comp_index: int, mount_lid: int,
                body_mm: tuple[float, float] | None
                ) -> tuple[BaseGeometry, BaseGeometry, BaseGeometry | None]:
    """``(pads, body, exposed pad or None)`` of a part on its mounting layer.

    The body is the package's size, turned with the part and centred on the
    middle of its pads' extent in the part's own frame: a footprint's origin
    is often pin 1 or a connector's corner, not the body's centre. Without a
    package size, the pads' minimum rotated rectangle."""
    from shapely import affinity

    from heta.geometry.altium_geometry import _pad_polygon

    pads = []
    for p in board.extract.pads:
        if p.component_index != comp_index:
            continue
        if p.layer_id not in (mount_lid, MULTI_LAYER_ID) and not p.is_through_hole:
            continue
        g = _pad_polygon(p, mount_lid)
        if g is not None and not g.is_empty:
            pads.append(g)
    comp = board.extract.pcb_components[comp_index]
    if not pads and is_placed(comp.parameters):
        return _placed_shapes(board, comp_index, mount_lid)
    pad_geom = shapely.union_all(pads) if pads else shapely.Polygon()
    cx, cy = comp.center.x, comp.center.y
    bx, by = cx, cy
    if not pad_geom.is_empty:
        local = affinity.rotate(pad_geom, -comp.rotation_deg, origin=(cx, cy))
        x0, y0, x1, y1 = local.bounds
        mid = affinity.rotate(shapely.Point(0.5 * (x0 + x1), 0.5 * (y0 + y1)),
                              comp.rotation_deg, origin=(cx, cy))
        bx, by = mid.x, mid.y
    if body_mm is not None:
        lx, ly = body_mm
        body = shapely.box(-lx / 2, -ly / 2, lx / 2, ly / 2)
        body = affinity.rotate(body, comp.rotation_deg, origin=(0, 0))
        body = affinity.translate(body, bx, by)
    elif not pad_geom.is_empty:
        body = pad_geom.minimum_rotated_rectangle
    else:
        body = shapely.Point(cx, cy).buffer(0.5)
    return pad_geom, body, exposed_pad(pads)


def _placed_shapes(board, comp_index: int, mount_lid: int
                   ) -> tuple[BaseGeometry, BaseGeometry, BaseGeometry | None]:
    """A hand-placed part's ``(pads, body, exposed pad)``: its rectangle is
    the body, and the copper under it on its mounting layer its pads (each
    net's piece a pad; the largest the exposed pad when it clearly is)."""
    body = None
    for b in board.extract.component_bodies:
        if b.component_index == comp_index and len(b.outline) >= 3:
            body = shapely.Polygon([(q.x, q.y) for q in b.outline]).buffer(0)
            break
    if body is None:
        c = board.extract.pcb_components[comp_index].center
        body = shapely.Point(c.x, c.y).buffer(0.5)
    pieces: list[BaseGeometry] = []
    for (lid, _net), geom in (board.copper_shapes or {}).items():
        if lid != mount_lid or geom is None or geom.is_empty:
            continue
        cut = geom.intersection(body)
        if cut.is_empty:
            continue
        parts = list(getattr(cut, "geoms", [cut]))
        pieces.extend(g for g in parts if g.geom_type == "Polygon" and g.area > 1e-6)
    pad_geom = shapely.union_all(pieces) if pieces else shapely.Polygon()
    return pad_geom, body, exposed_pad(pieces)


def exposed_pad(pads: list[BaseGeometry]) -> BaseGeometry | None:
    """The exposed (thermal) pad among a part's pad polygons: the largest,
    when it is at least :data:`EP_AREA_RATIO` times every other's area."""
    if len(pads) < 2:
        return None
    by_area = sorted(pads, key=lambda g: g.area, reverse=True)
    if by_area[0].area >= EP_AREA_RATIO * by_area[1].area:
        return by_area[0]
    return None


def _part_body(b: BodyShape, li: int, mesh, emissivity: float, open_share: np.ndarray,
               info: BuildInfo, two_resistor: bool) -> PartBody | None:
    """The model's body for *b* on stack layer *li*: shades the board under
    it (``open_share`` set to 0 there) unless it stands clear, and joins
    the board to it across the gap unless it is a two-resistor part's case."""
    if b.outline.is_empty or b.outline.area <= 0:
        return None
    pb = PartBody(b.designator, li, top_area_mm2=b.top_area_mm2,
                  side_area_mm2=b.side_area_mm2 if b.height_known else 0.0,
                  height_mm=b.height_mm, perimeter_mm=b.perimeter_mm,
                  emissivity=emissivity, source=b.source)
    info.bodies[b.designator] = b.source
    if not b.height_known:
        info.bodies_no_height.append(b.designator)
    if not b.gap_assumed and b.z_bottom_mm > OPEN_GAP_MM:
        pb.bottom_area_mm2 = b.bottom_area_mm2
        info.bodies_open.append(b.designator)
        return pb
    covered = mesh.tris_in(b.outline)
    if not covered.any():
        return pb
    open_share[covered] = 0.0
    shade = mesh.node_area(covered.astype(np.float64))
    nodes = np.nonzero(shade > 0)[0]
    pb.shade_nodes = nodes
    pb.shade_area_mm2 = shade[nodes]
    if two_resistor:
        # theta_JB (JESD51-8) is measured with all the junction's heat to the
        # board, including what crosses from the moulding into the board
        # under it: a gap path as well would count that twice.
        return pb
    pb.gap_mm = max(b.gap_mm, MIN_GAP_MM)
    if b.gap_assumed:
        info.bodies_gap_assumed.append(b.designator)
    return pb


def build_model(board, shapes: Mapping[tuple[int, str], BaseGeometry],
                parts: list[ResolvedPart], settings: ThermalSettings,
                ply_materials: Mapping[str, str] | None = None,
                progress: Callable[[str], None] | None = None,
                edits: ModelEdits | None = None,
                bodies: Mapping[str, BodyShape] | None = None,
                detail: Callable[[str], None] | None = None
                ) -> tuple[ThermalModel, BuildInfo]:
    """*progress* hears each stage; *detail*, when given, the lines under
    a stage (the model's size), which otherwise go to *progress*."""
    def say(msg: str) -> None:
        log.info(msg)
        if progress is not None:
            progress(msg)

    def say_detail(msg: str) -> None:
        if detail is None:
            say(msg)
        else:
            log.info(msg)
            detail(msg)

    info = BuildInfo()
    ply_materials = ply_materials or {}
    layers, r_between, pitch = _stack(board, settings, ply_materials, info)
    layer_ids = [lay.layer_id for lay in layers]
    n_l = len(layers)
    outline = board_outline(board)
    copper = layer_copper(shapes, layer_ids)
    barrels = _barrels(board, layer_ids, settings)
    if edits is not None:
        for li, lid in enumerate(layer_ids):
            if lid in edits.filled_layer_ids:
                copper[li] = outline
                info.notes.append(f"{layers[li].name}: solid copper over the whole board "
                                  "(scenario).")
        for x, y, drill in edits.vias:
            barrels.append((x, y, 0, n_l - 1, _barrel_area(drill, settings.via_plating_mm),
                            SCENARIO_VIA))
        info.n_scenario_vias = len(edits.vias)
    info.n_barrels = len(barrels)

    # Part geometry first: pad edges and bodies are already in the copper,
    # so they only need their nodes found after meshing.
    comp_index = {c.designator: i for i, c in enumerate(board.extract.pcb_components)}
    active = [p for p in parts if p.dissipates]
    say(f"Meshing the board ({n_l} layers, {len(barrels)} barrels)…")
    mesh = build_mesh(outline, copper, layer_ids, [(b[0], b[1]) for b in barrels],
                      max_area_mm2=settings.mesh_max_area_mm2 or None,
                      simplify_mm=settings.mesh_simplify_mm)
    model_barrels = [Barrel(node=int(mesh.points[i]), top=b[2], bottom=b[3],
                            area_mm2=b[4], label=b[5])
                     for i, b in enumerate(barrels) if mesh.points[i] >= 0]

    top_open = np.ones(mesh.n_tris)
    bottom_open = np.ones(mesh.n_tris)
    area = mesh.tri_area
    model_parts: list[PartThermal] = []
    em_case = mt.emissivities()[mt.DEFAULT_PACKAGE_EMISSIVITY].value
    model_bodies: dict[str, PartBody] = {}
    if settings.part_bodies and bodies:
        for rp in parts:
            b = bodies.get(rp.designator)
            ci = comp_index.get(rp.designator)
            if b is None or ci is None or not rp.fitted or rp.excluded:
                continue
            li = _mount_index(rp.side, n_l)
            pb = _part_body(b, li, mesh, em_case, top_open if li == 0 else bottom_open, info,
                            rp.two_resistor and rp.dissipates)
            if pb is not None:
                model_bodies[rp.designator] = pb
    for rp in active:
        ci = comp_index.get(rp.designator)
        if ci is None:
            info.parts_unplaced.append(rp.designator)
            continue
        li = _mount_index(rp.side, n_l)
        pad_geom, body, ep = part_shapes(board, ci, layer_ids[li], rp.body_mm)
        margin = rp.heat_margin_mm
        if margin is not None and rp.two_resistor:
            # θJB is junction to board through the leads, balls or exposed
            # pad (JESD51-8): a packaged part's heat stays on its pads.
            info.parts_margin_ignored.append(rp.designator)
            margin = None
        use_ep = (settings.exposed_pad_path and rp.two_resistor and ep is not None
                  and rp.theta_jc_bot is not None and margin is None)
        spread: tuple[np.ndarray, np.ndarray] | None = None
        if margin is not None:
            # The user's heat area: the body inset by the margin, evenly.
            region = heat_region(body, margin)
            if region is None:
                info.notes.append(f"{rp.designator}: a {margin:g} mm heat margin leaves no "
                                  "area inside its body; its heat goes in at its centre.")
                region = body.centroid.buffer(1e-3)
            spread = area_weights(mesh, region)
            info.parts_heat_area.append(rp.designator)
        else:
            attach = ep if use_ep and ep is not None else pad_geom
            sel = mesh.tris_in(attach.buffer(1e-3)) if not attach.is_empty else \
                np.zeros(mesh.n_tris, dtype=bool)
            if sel.any():
                w = np.zeros(mesh.n_nodes)
                for k in range(3):
                    np.add.at(w, mesh.tris[sel, k], area[sel] / 3.0)
                nz = np.nonzero(w)[0]
                spread = (nz, w[nz] / w[nz].sum())
            elif not body.is_empty:
                # No pads on the mesh (a part placed over bare laminate, or
                # its pads too small for it): spread over its whole body.
                spread = area_weights(mesh, body)
                info.parts_no_pads.append(rp.designator)
        if spread is None:
            # Nothing on the mesh at all: the node nearest the part's centre.
            c = board.extract.pcb_components[ci].center
            node = int(np.argmin(np.hypot(mesh.xy[:, 0] - c.x, mesh.xy[:, 1] - c.y)))
            spread = (np.array([node]), np.array([1.0]))
            info.notes.append(f"{rp.designator}: neither pads nor body on the mesh; its heat "
                              "goes in at its centre.")
        nodes, weights = spread
        foot = body.union(pad_geom) if not pad_geom.is_empty else body
        inside = shapely.contains_xy(foot.buffer(1e-3), mesh.xy[:, 0], mesh.xy[:, 1])
        pt = PartThermal(designator=rp.designator, power_w=float(rp.power_w or 0.0),
                         layer=li, nodes=nodes, weights=weights,
                         case_emissivity=em_case, footprint_nodes=np.nonzero(inside)[0])
        if rp.two_resistor:
            pt.theta_jc, pt.theta_jb = rp.theta_jc, rp.theta_jb
            if use_ep:
                pt.theta_jb = rp.theta_jc_bot
                pt.board_path = BOARD_PATH_EP
                info.parts_exposed_pad.append(rp.designator)
            pt.case_area_mm2 = float(body.area)
            if rp.designator not in model_bodies:
                covered = mesh.tris_in(body)
                if li == 0:
                    top_open[covered] = 0.0
                else:
                    bottom_open[covered] = 0.0
            info.parts_two_resistor.append(rp.designator)
        model_parts.append(pt)
        info.parts_modelled.append(rp.designator)

    minx, miny, maxx, maxy = outline.bounds
    if settings.orientation == "vertical":
        length = (maxy - miny) * 1e-3
        top_kind = bottom_kind = FACE_VERTICAL
    else:
        length = outline.area / max(outline.exterior.length if outline.geom_type == "Polygon"
                                    else outline.length, 1e-9) * 1e-3
        top_kind, bottom_kind = FACE_UP, FACE_DOWN
    info.face_length_m = length
    faces = []
    for kind, h_fixed in ((top_kind, settings.h_top), (bottom_kind, settings.h_bottom)):
        faces.append(Face(kind=kind, h_mode=settings.h_mode, h_fixed=h_fixed,
                          air_speed=settings.air_speed_m_s,
                          length_m=(maxx - minx) * 1e-3 if settings.h_mode == "forced"
                          else length,
                          emissivity=settings.emissivity, radiation=settings.radiation))
    model = ThermalModel(mesh=mesh, layers=layers, r_between=r_between, top=faces[0],
                         bottom=faces[1], barrels=model_barrels, parts=model_parts,
                         bodies=list(model_bodies.values()),
                         top_open=top_open, bottom_open=bottom_open,
                         k_copper_barrel=mt.conductors()[settings.conductor].k,
                         pitch_mm=pitch)
    if info.bodies:
        by: dict[str, int] = {}
        for src in info.bodies.values():
            by[src] = by.get(src, 0) + 1
        line = "Part bodies: " + ", ".join(f"{n} {src}" for src, n in sorted(by.items()))
        if info.bodies_gap_assumed:
            line += f"; gap under {len(info.bodies_gap_assumed)} assumed 0.1 mm"
        if info.bodies_open:
            line += f"; {len(info.bodies_open)} standing clear (open underside)"
        info.notes.append(line + ".")
    if info.parts_heat_area:
        info.notes.append("Heat spread over the body inset by a margin (the heat area): "
                          + ", ".join(info.parts_heat_area) + ".")
    if info.parts_margin_ignored:
        info.notes.append("Heat margin not used for parts with a package model (θJC and "
                          "θJB): their heat goes in through their pads, as θJB is "
                          "measured: " + ", ".join(info.parts_margin_ignored) + ".")
    if info.parts_no_pads:
        info.notes.append("No pads on the mesh, heat spread over the whole body: "
                          + ", ".join(info.parts_no_pads) + ".")
    say_detail(f"Model ready: {mesh.n_nodes} nodes x {n_l} layers, {len(model_parts)} heat "
        f"source(s), {len(model_barrels)} barrels.")
    return model, info
