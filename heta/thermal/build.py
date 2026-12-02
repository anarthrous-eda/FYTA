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
  size, else the pads' extent).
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

from heta.importers.altium.extract import STACK_PLY_COPPER, STACK_PLY_SOLDERMASK
from heta.parts import ResolvedPart
from heta.settings import ThermalSettings
from heta.thermal import materials as mt
from heta.thermal.convection import FACE_DOWN, FACE_UP, FACE_VERTICAL
from heta.thermal.fem import Barrel, Face, PartThermal, SheetLayer, ThermalModel
from heta.thermal.mesh import build_mesh

log = logging.getLogger(__name__)

#: Altium's multi-layer pad layer id (through-hole pads).
MULTI_LAYER_ID = 74


@dataclass
class BuildInfo:
    """What the build used, for the Checklist and the report."""
    materials: dict[str, str] = field(default_factory=dict)      # ply -> material
    assumed_plies: list[str] = field(default_factory=list)
    n_barrels: int = 0
    parts_modelled: list[str] = field(default_factory=list)
    parts_two_resistor: list[str] = field(default_factory=list)
    parts_unplaced: list[str] = field(default_factory=list)
    face_length_m: float = 0.0
    notes: list[str] = field(default_factory=list)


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
    pad_geom = shapely.union_all(pads) if pads else shapely.Polygon()
    comp = board.extract.pcb_components[comp_index]
    if body_mm is not None:
        lx, ly = body_mm
        body = shapely.box(-lx / 2, -ly / 2, lx / 2, ly / 2)
        body = affinity.rotate(body, comp.rotation_deg, origin=(0, 0))
        body = affinity.translate(body, comp.center.x, comp.center.y)
    elif not pad_geom.is_empty:
        body = pad_geom.minimum_rotated_rectangle
    else:
        body = shapely.Point(comp.center.x, comp.center.y).buffer(0.5)
    return pad_geom, body


def build_model(board, shapes: Mapping[tuple[int, str], BaseGeometry],
                parts: list[ResolvedPart], settings: ThermalSettings,
                ply_materials: Mapping[str, str] | None = None,
                progress: Callable[[str], None] | None = None
                ) -> tuple[ThermalModel, BuildInfo]:
    def say(msg: str) -> None:
        log.info(msg)
        if progress is not None:
            progress(msg)

    info = BuildInfo()
    ply_materials = ply_materials or {}
    layers, r_between, pitch = _stack(board, settings, ply_materials, info)
    layer_ids = [lay.layer_id for lay in layers]
    n_l = len(layers)
    outline = board_outline(board)
    copper = layer_copper(shapes, layer_ids)
    barrels = _barrels(board, layer_ids, settings)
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
    for rp in active:
        ci = comp_index.get(rp.designator)
        if ci is None:
            info.parts_unplaced.append(rp.designator)
            continue
        li = _mount_index(rp.side, n_l)
        pad_geom, body = _part_geometry(board, ci, layer_ids[li], rp.body_mm)
        sel = mesh.tris_in(pad_geom.buffer(1e-3)) if not pad_geom.is_empty else \
            np.zeros(mesh.n_tris, dtype=bool)
        if not sel.any():
            # No pads on the mesh: the node nearest the part's centre.
            c = board.extract.pcb_components[ci].center
            node = int(np.argmin(np.hypot(mesh.xy[:, 0] - c.x, mesh.xy[:, 1] - c.y)))
            nodes, weights = np.array([node]), np.array([1.0])
            info.notes.append(f"{rp.designator}: no pads on the mesh; its heat goes in at "
                              "its centre.")
        else:
            w = np.zeros(mesh.n_nodes)
            for k in range(3):
                np.add.at(w, mesh.tris[sel, k], area[sel] / 3.0)
            nodes = np.nonzero(w)[0]
            weights = w[nodes] / w[nodes].sum()
        pt = PartThermal(designator=rp.designator, power_w=float(rp.power_w or 0.0),
                         layer=li, nodes=nodes, weights=weights,
                         case_emissivity=em_case)
        if rp.two_resistor:
            pt.theta_jc, pt.theta_jb = rp.theta_jc, rp.theta_jb
            pt.case_area_mm2 = float(body.area)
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
                         top_open=top_open, bottom_open=bottom_open,
                         k_copper_barrel=mt.conductors()[settings.conductor].k,
                         pitch_mm=pitch)
    say(f"Model ready: {mesh.n_nodes} nodes x {n_l} layers, {len(model_parts)} heat "
        f"source(s), {len(model_barrels)} barrels.")
    return model, info
