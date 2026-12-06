"""The model's solids in the board's solve.

:func:`build_chassis` turns a placed :class:`fyta.chassis.setup.ChassisSetup`
into a :class:`ChassisSolids`, an add-on to the board's model
(:class:`fyta.thermal.fem.Extra`) with unknowns of its own:

* a solid of **one temperature** is one unknown. Its surface, by facing (up,
  down, sideways, from its outward normals) and by the air it sees (inside
  or outside an enclosure), loses heat by natural convection (or the board's
  forced air) and radiation at its emissivity, re-evaluated each iteration
  at its temperature. Faces in contact with something lose nothing. The
  correlation lengths: a vertical face as tall as the part, an up or down
  face its plan area over its perimeter (Incropera's L = A / P).
* a **conducting** solid is its voxels (:mod:`fyta.chassis.voxel`), each an
  unknown, joined to its neighbours by ``k_eff h``; ``k_eff`` is the
  material's scaled by the part's true volume over its voxels', so a thin
  wall carried by one voxel layer conducts as its real thickness does. Its
  exposed voxel faces lose heat like a solid's faces, each group (facing x
  air) at its own mean temperature, scaled to the mesh's true area.
* every **contact** (:mod:`fyta.chassis.contacts`) is a conductance between
  the two sides: a solid's unknown (or its voxels on the contact face), the
  board's nodes under the region on its top or bottom layer (by node area),
  or a part body's node. Where both sides are many unknowns, each of the
  side with more is joined to the nearest of the other, its share of the
  conductance by weight.

In an enclosure (:mod:`fyta.chassis.enclosure`) the board's ambient is the
box's air; the solids' outward faces see the room (``out_air_c``,
``out_sur_c``), their inward faces the box's air and the board's
surroundings, and the board's radiation (``inject_w``) is put into their
inward faces by area.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import shapely

from fyta.chassis import voxel as vx
from fyta.chassis.contacts import (
    BOARD_BOTTOM,
    BOARD_TOP,
    Contact,
    board_targets,
    body_targets,
    find_contacts,
    joint_r_m2k_w,
    thickness_at,
)
from fyta.chassis.model import PLANE_AXES, ModelFile, ModelPart
from fyta.chassis.setup import ROLE_CONDUCTING, ROLE_SOLID, ChassisSetup, SolidSetup
from fyta.thermal.convection import FACE_DOWN, FACE_UP, FACE_VERTICAL, natural_h, radiation_h

log = logging.getLogger(__name__)

ENV_CONTACT, ENV_OUT, ENV_IN = 0, 1, 2
_KIND_FACE = {vx.KIND_UP: FACE_UP, vx.KIND_DOWN: FACE_DOWN, vx.KIND_SIDE: FACE_VERTICAL}
#: Reference coefficient for the one-temperature check (W/(m^2 K)): natural
#: convection and radiation from a warm wall, the order of 5 + 5.
H_CHECK = 10.0
#: Every unknown of the add-on is held to the ambient by this (W/K).
G_FLOOR = 1e-9


@dataclass
class Solid:
    path: str
    setup: SolidSetup
    part: ModelPart                    # in the board's frame
    conducting: bool
    #: One temperature: area (m^2) by (env, kind).
    areas: dict[tuple[int, int], float] = field(default_factory=dict)
    #: Correlation length (m) by kind.
    lengths: dict[int, float] = field(default_factory=dict)
    vox: vx.VoxelSolid | None = None
    face_env: np.ndarray | None = None
    k_eff: float = 0.0
    offset: int = 0
    notes: list[str] = field(default_factory=list)

    @property
    def n(self) -> int:
        return self.vox.n if self.vox is not None else 1

    def inside_area_m2(self) -> float:
        if self.vox is not None and self.face_env is not None:
            return float((self.face_env == ENV_IN).sum()) * self.vox.face_area_mm2 * 1e-6
        return sum(a for (e, _k), a in self.areas.items() if e == ENV_IN)


@dataclass
class _End:
    """One side of a link: ``(kind, ref, weight, position mm)`` entries;
    kind "x" (this add-on's local unknown), "board" (layer, node) or
    "body" (designator)."""
    entries: list[tuple[str, Any, float, np.ndarray]]


@dataclass
class Link:
    contact: Contact
    a: _End
    b: _End
    g: float            # W/K
    r_m2k_w: float


@dataclass
class SolidResult:
    path: str
    role: str
    material: str
    t_c: float
    t_min_c: float
    t_max_c: float
    power_w: float
    conv_w: float
    rad_w: float
    #: Conducting: each voxel's temperature and the voxel centres (mm).
    t_voxels: np.ndarray | None = None
    centres: np.ndarray | None = None
    h_mm: float = 0.0


@dataclass
class ContactResult:
    key: str
    lower: str
    upper: str
    area_mm2: float
    gap_mm: float
    r_k_cm2_w: float
    g_w_k: float
    heat_w: float       # lower -> upper


@dataclass
class ChassisResult:
    solids: dict[str, SolidResult] = field(default_factory=dict)
    contacts: list[ContactResult] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    #: Convection from the solids' inward faces into the box's air (W).
    conv_in_w: float = 0.0
    #: Area-weighted temperature of the inward faces (deg C), None if none.
    wall_in_c: float | None = None
    inside_area_m2: float = 0.0
    #: In a box: the air inside, the radiation node (the inside's mean
    #: radiant temperature) and the heat vented to the room.
    air_in_c: float | None = None
    radiation_in_c: float | None = None
    vent_w: float = 0.0


class ChassisSolids:
    """The add-on (see the module doc)."""
    name = "chassis"

    def __init__(self, solids: list[Solid], links: list[Link], *, forced: bool = False,
                 vertical: bool = False, p_ratio: float = 1.0, air_speed: float = 0.0) -> None:
        self.solids = solids
        self.links = links
        self.forced = forced
        self.vertical = vertical
        self.p_ratio = p_ratio
        self.air_speed = air_speed
        self.notes: list[str] = []
        #: The board's box: two more unknowns (the air inside, the radiation
        #: inside), the vent's conductance to the room (W/K) and the room's
        #: radiation surroundings for the outward faces (deg C).
        self.enclosed = False
        self.g_vent = 0.0
        self.room_sur_c: float | None = None
        at = 0
        for s in solids:
            s.offset = at
            at += s.n
        self._n = at

    # --- the Extra protocol -------------------------------------------------

    def size(self, model) -> int:
        return self._n + (2 if self.enclosed else 0)

    def box_nodes(self, model, base: int) -> tuple[int, int, float] | None:
        if not self.enclosed:
            return None
        return base + self._n, base + self._n + 1, self.g_vent

    def _resolve(self, model, base: int, end: _End) -> list[tuple[int, float, np.ndarray]]:
        by_des = None
        out = []
        for kind, ref, w, pos in end.entries:
            if kind == "x":
                out.append((base + int(ref), w, pos))
            elif kind == "board":
                layer, node = ref
                out.append((int(model.uid(layer, node)), w, pos))
            else:
                if by_des is None:
                    by_des = {b.designator: u for b, u in model.body_nodes()}
                u = by_des.get(ref)
                if u is not None:
                    out.append((int(u), w, pos))
        return out

    def _couplings(self, model, base: int, lk: Link
                   ) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
        """A link as ``(a unknowns, b unknowns, conductances)``."""
        ea = self._resolve(model, base, lk.a)
        eb = self._resolve(model, base, lk.b)
        if not ea or not eb:
            return []
        if len(ea) < len(eb):
            ea, eb = eb, ea
        ua = np.array([e[0] for e in ea])
        wa = np.array([e[1] for e in ea], dtype=np.float64)
        wa = wa / wa.sum()
        if len(eb) == 1:
            return [(ua, np.full(len(ua), eb[0][0]), lk.g * wa)]
        pa = np.array([e[2] for e in ea])
        pb = np.array([e[2] for e in eb])
        ub = np.array([e[0] for e in eb])
        d = ((pa[:, None, :] - pb[None, :, :]) ** 2).sum(axis=2)
        return [(ua, ub[np.argmin(d, axis=1)], lk.g * wa)]

    def conduction(self, model, base: int):
        rows: list[np.ndarray] = []
        cols: list[np.ndarray] = []
        vals: list[np.ndarray] = []

        def couple(a, b, g):
            a, b, g = np.atleast_1d(a), np.atleast_1d(b), np.atleast_1d(g)
            rows.extend((a, b, a, b))
            cols.extend((a, b, b, a))
            vals.extend((g, g, -g, -g))

        for s in self.solids:
            if s.vox is not None and len(s.vox.pairs):
                g = s.k_eff * s.vox.grid.h * 1e-3
                couple(base + s.offset + s.vox.pairs[:, 0], base + s.offset + s.vox.pairs[:, 1],
                       np.full(len(s.vox.pairs), g))
        for lk in self.links:
            for a, b, g in self._couplings(model, base, lk):
                couple(a, b, g)
        return rows, cols, vals

    def add_heat(self, model, base: int, q: np.ndarray) -> None:
        for s in self.solids:
            p = s.setup.power_w
            if not p:
                continue
            if s.vox is None:
                q[base + s.offset] += p
            else:
                q[base + s.offset:base + s.offset + s.n] += p / s.n

    def _h(self, kind: int, env: int, t_s: float, t_air: float, length: float) -> float:
        face = FACE_VERTICAL if self.vertical else _KIND_FACE[kind]
        # Forced air reaches the inside of a box (its fan) or an open model;
        # a box's outside is in the room's still air.
        if self.forced and not (env == ENV_OUT and self.enclosed):
            from fyta.thermal.convection import forced_h
            return forced_h(self.air_speed, t_s, t_air, length, self.p_ratio).h
        return natural_h(face, t_s, t_air, max(length, 1e-3), self.p_ratio).h

    def _refs(self, env: int, base: int, rise: np.ndarray, ambient_c: float,
              t_sur: float) -> tuple[float, float]:
        """The air's and the surroundings' temperatures a face sees: in a
        box, the inside faces the box's nodes, the outside faces the room
        (the solve's ambient) and its surroundings."""
        if self.enclosed:
            if env == ENV_IN:
                return (ambient_c + float(rise[base + self._n]),
                        ambient_c + float(rise[base + self._n + 1]))
            return ambient_c, (self.room_sur_c if self.room_sur_c is not None else ambient_c)
        return ambient_c, t_sur

    def _terms(self, base: int, rise: np.ndarray, ambient_c: float, t_sur: float):
        """Yield ``(unknowns, g_conv, g_rad, air rise, sur rise, env, area
        m^2 per unknown)`` per group of faces at the current rises."""
        for s in self.solids:
            eps = s.setup.eps()
            if s.vox is None:
                u = base + s.offset
                ts = ambient_c + rise[u]
                for (env, kind), area in s.areas.items():
                    if env == ENV_CONTACT or area <= 0:
                        continue
                    t_air, t_s = self._refs(env, base, rise, ambient_c, t_sur)
                    gc = self._h(kind, env, ts, t_air, s.lengths.get(kind, 0.05)) * area
                    gr = radiation_h(eps, ts, t_s) * area
                    yield (np.array([u]), np.array([gc]), np.array([gr]),
                           t_air - ambient_c, t_s - ambient_c, env, np.array([area]))
            else:
                assert s.face_env is not None
                a = s.vox.face_area_mm2 * 1e-6
                for env in (ENV_OUT, ENV_IN):
                    for kind in (vx.KIND_UP, vx.KIND_DOWN, vx.KIND_SIDE):
                        sel = (s.face_env == env) & (s.vox.face_kind == kind)
                        if not sel.any():
                            continue
                        u = base + s.offset + s.vox.face_node[sel]
                        t = ambient_c + rise[u]
                        t_air, t_s = self._refs(env, base, rise, ambient_c, t_sur)
                        h = self._h(kind, env, float(t.mean()), t_air,
                                    s.lengths.get(kind, 0.05))
                        gc = np.full(len(u), h * a)
                        gr = radiation_h(eps, t, t_s) * a
                        yield (u, gc, gr, t_air - ambient_c, t_s - ambient_c, env,
                               np.full(len(u), a))

    def iterate(self, model, base, rise, ambient_c, t_sur, diag, extra, box=None) -> None:
        # A whisker to the ambient on every unknown of its own, so a piece
        # cut off from everything (all its faces in contact, no link) cannot
        # make the matrix singular; 1e-9 W/K is far below any real path.
        diag[base:base + self.size(model)] += G_FLOOR
        for u, gc, gr, air_r, sur_r, env, _a in self._terms(base, rise, ambient_c, t_sur):
            np.add.at(diag, u, gc + gr)
            if box is not None and env == ENV_IN:
                np.add.at(box[0], u, gc)
                np.add.at(box[1], u, gr)
            else:
                np.add.at(extra, u, gc * air_r + gr * sur_r)

    def report(self, model, base, rise, ambient_c, t_sur):
        res = ChassisResult(notes=list(self.notes))
        per: dict[str, list[float]] = {s.path: [0.0, 0.0] for s in self.solids}
        owner = np.empty(self._n, dtype=object)
        for s in self.solids:
            owner[s.offset:s.offset + s.n] = s.path
        conv = rad = 0.0
        conv_in = 0.0
        wall_t = wall_a = 0.0
        for u, gc, gr, air_r, sur_r, env, area in self._terms(base, rise, ambient_c, t_sur):
            r = rise[u]
            c = gc * (r - air_r)
            rr = gr * (r - sur_r)
            conv += float(c.sum())
            rad += float(rr.sum())
            path = owner[int(u[0]) - base]
            per[path][0] += float(c.sum())
            per[path][1] += float(rr.sum())
            if env == ENV_IN:
                conv_in += float(c.sum())
                wall_t += float(((ambient_c + r) * area).sum())
                wall_a += float(area.sum())
        for s in self.solids:
            t = ambient_c + rise[base + s.offset:base + s.offset + s.n]
            res.solids[s.path] = SolidResult(
                s.path, ROLE_CONDUCTING if s.vox is not None else ROLE_SOLID,
                s.setup.material, float(t.mean()), float(t.min()), float(t.max()),
                s.setup.power_w, per[s.path][0], per[s.path][1],
                t if s.vox is not None else None,
                s.vox.centres if s.vox is not None else None,
                s.vox.grid.h if s.vox is not None else 0.0)
        for lk in self.links:
            flow = 0.0
            ends_a = {u for u, _w, _p in self._resolve(model, base, lk.a)}
            cps = self._couplings(model, base, lk)
            for a, b, g in cps:
                # a -> b; positive from the link's lower side to its upper.
                f = float((g * (rise[a] - rise[b])).sum())
                flow += f if int(a[0]) in ends_a else -f
            if not cps:
                continue
            c = lk.contact
            res.contacts.append(ContactResult(c.key, c.lower, c.upper, c.area_mm2, c.gap_mm,
                                              lk.r_m2k_w * 1e4, lk.g, flow))
        res.conv_in_w = conv_in
        res.wall_in_c = wall_t / wall_a if wall_a > 0 else None
        res.inside_area_m2 = sum(s.inside_area_m2() for s in self.solids)
        if self.enclosed:
            res.air_in_c = ambient_c + float(rise[base + self._n])
            res.radiation_in_c = ambient_c + float(rise[base + self._n + 1])
            res.vent_w = self.g_vent * float(rise[base + self._n])
        routes = {"chassis convection": conv, "chassis radiation": rad}
        return routes, res


# --- building ---------------------------------------------------------------------

def _kind_of(nz: np.ndarray) -> np.ndarray:
    return np.where(nz > 0.7, vx.KIND_UP, np.where(nz < -0.7, vx.KIND_DOWN, vx.KIND_SIDE))


def _contact_mask(points: np.ndarray, normals: np.ndarray, me: str,
                  contacts: list[Contact], tol: float) -> np.ndarray:
    """Points on *me*'s faces that lie in one of its contact regions."""
    mask = np.zeros(len(points), dtype=bool)
    for c in contacts:
        if me not in (c.lower, c.upper):
            continue
        sgn = 1 if me == c.lower else -1
        plane = c.c_lower if me == c.lower else c.c_upper
        u, v = PLANE_AXES[c.axis]
        sel = (normals[:, c.axis] * sgn > 0.7) & (np.abs(points[:, c.axis] - plane) <= tol)
        if sel.any():
            idx = np.nonzero(sel)[0]
            inside = shapely.contains_xy(c.region.buffer(1e-3), points[idx, u], points[idx, v])
            mask[idx[inside]] = True
    return mask


def _lengths(part: ModelPart) -> dict[int, float]:
    lo, hi = part.bounds
    plan = part.outline(2)
    a = plan.area if not plan.is_empty else float((hi[0] - lo[0]) * (hi[1] - lo[1]))
    p = plan.length if not plan.is_empty else 2 * float((hi[0] - lo[0]) + (hi[1] - lo[1]))
    lh = max(a / max(p, 1e-9), 1.0) * 1e-3
    return {vx.KIND_UP: lh, vx.KIND_DOWN: lh, vx.KIND_SIDE: max(hi[2] - lo[2], 1.0) * 1e-3}


def one_temperature_check(part: ModelPart, setup: SolidSetup) -> str | None:
    """A note when one temperature flatters a part: heat spreads only
    about ``sqrt(k t / 2h)`` along a wall of thickness t before the air
    takes it (a fin's 1 / m, both faces cooled); a part much larger than
    that is far from one temperature."""
    lo, hi = part.bounds
    half = 0.5 * float(np.max(hi - lo))
    t = max(part.thickness_mm, 0.05)
    k = setup.k_w_mk()
    lam = float(np.sqrt(k * t * 1e-3 / (2 * H_CHECK))) * 1e3
    if half > lam:
        return (f"{part.path}: {2 * half:.0f} mm across, but heat spreads only about "
                f"{lam:.0f} mm in {t:.1f} mm of {setup.material} (k {k:g} W/(m K)) before the "
                "air takes it: one temperature flatters it; make it conducting.")
    return None


def build_chassis(setup: ChassisSetup, mf: ModelFile, outline, thickness: float, model,
                  bodies: dict | None, *, air: vx.AirMap | None = None, settings=None,
                  enclosed: bool = False) -> ChassisSolids | None:
    """The placed model's solids as an add-on to *model* (module doc)."""
    to_board = setup.to_board()
    skip = setup.left_out()
    parts: dict[str, ModelPart] = {}
    for p in mf.parts:
        if p.path in skip:
            continue
        s = setup.solid(p.path) if p.path in setup.solids else None
        if s is None or s.role not in (ROLE_SOLID, ROLE_CONDUCTING):
            continue
        parts[p.path] = p.transformed(to_board)
    if not parts:
        return None
    targets = board_targets(outline, thickness) + body_targets(bodies or {}, thickness)
    contacts = [c for c in find_contacts(parts, targets) if setup.contact(c.key).on]
    notes: list[str] = []
    solids: list[Solid] = []
    by_path: dict[str, Solid] = {}
    for path, part in parts.items():
        ss = setup.solids[path]
        s = Solid(path, ss, part, ss.role == ROLE_CONDUCTING, lengths=_lengths(part))
        if s.conducting:
            lo, hi = part.bounds
            h = setup.voxel_mm or vx.auto_voxel(part.thickness_mm, hi - lo,
                                                volume_mm3=part.volume_mm3)
            vs = vx.voxel_solid(part.tris, h, area_mm2=part.area_mm2,
                                volume_mm3=part.volume_mm3)
            s.vox = vs
            s.k_eff = ss.k_w_mk() * float(np.clip(part.volume_mm3 / max(vs.n * h ** 3, 1e-12),
                                                  0.05, 5.0))
            env = np.full(len(vs.face_node), ENV_OUT, dtype=np.int8)
            if air is not None:
                on_face = vs.centres[vs.face_node] + vs.face_normal * 0.5 * h
                env = air.classify_faces(on_face, vs.face_normal).astype(np.int8)
            cm = _contact_mask(vs.centres[vs.face_node] + vs.face_normal * 0.5 * h,
                               vs.face_normal, path, contacts, tol=0.75 * h)
            env[cm] = ENV_CONTACT
            s.face_env = env
            s.notes.extend(f"{path}: {n}" for n in vs.notes)
            notes.append(f"{path}: conducting, {vs.n} voxels of {h:.2g} mm.")
        else:
            n = part.normals
            cent = part.tris.mean(axis=1)
            kind = _kind_of(n[:, 2])
            if air is not None:
                env = air.classify_faces(cent, n).astype(np.int8)
            else:
                env = np.full(len(cent), ENV_OUT, dtype=np.int8)
            env[_contact_mask(cent, n, path, contacts, tol=0.05)] = ENV_CONTACT
            for e in (ENV_OUT, ENV_IN, ENV_CONTACT):
                for k in (vx.KIND_UP, vx.KIND_DOWN, vx.KIND_SIDE):
                    a = float(part.areas[(env == e) & (kind == k)].sum()) * 1e-6
                    if a > 0:
                        s.areas[(e, k)] = a
            msg = one_temperature_check(part, ss)
            if msg:
                notes.append(msg)
        solids.append(s)
        by_path[path] = s
    # Offsets, for the links' local unknowns.
    at = 0
    for s in solids:
        s.offset = at
        at += s.n
    mesh = model.mesh
    node_a = mesh.node_area()
    links: list[Link] = []
    n_l = model.n_layers
    for c in contacts:
        ends = []
        r_sides = 0.0
        for me in (c.lower, c.upper):
            end, r = _end(me, c, by_path, mesh, node_a, n_l, thickness)
            ends.append(end)
            r_sides += r
        if not ends[0].entries or not ends[1].entries:
            notes.append(f"Contact {c.describe()}: nothing to join it to, left out.")
            continue
        eps = [by_path[x].setup.eps() if x in by_path else 0.9 for x in (c.lower, c.upper)]
        r_joint = joint_r_m2k_w(c.gap_mm, setup.contact(c.key).r_k_cm2_w,
                                eps_a=eps[0], eps_b=eps[1])
        r = r_joint + r_sides
        g = c.area_mm2 * 1e-6 / max(r, 1e-12)
        links.append(Link(c, ends[0], ends[1], g, r))
    face = getattr(model, "top", None)
    forced = getattr(face, "h_mode", "natural") == "forced"
    vertical = getattr(face, "kind", FACE_UP) == FACE_VERTICAL
    out = ChassisSolids(solids, links, forced=forced, vertical=vertical,
                        p_ratio=getattr(face, "p_ratio", 1.0),
                        air_speed=getattr(face, "air_speed", 0.0))
    out.enclosed = enclosed
    out.notes = notes + [n for s in solids for n in s.notes]
    return out


def _end(me: str, c: Contact, by_path: dict[str, Solid], mesh, node_a: np.ndarray,
         n_l: int, thickness: float) -> tuple[_End, float]:
    """One side of a contact as link entries, and the side's own area
    resistance (m^2 K / W) for a solid of one temperature."""
    u, v = PLANE_AXES[c.axis]
    lower = me == c.lower
    plane = c.c_lower if lower else c.c_upper
    cen = c.region.representative_point()
    pos0 = np.zeros(3)
    pos0[u], pos0[v], pos0[c.axis] = cen.x, cen.y, plane
    if me in (BOARD_TOP, BOARD_BOTTOM):
        layer = 0 if me == BOARD_TOP else n_l - 1
        inside = np.nonzero(shapely.contains_xy(c.region, mesh.xy[:, 0], mesh.xy[:, 1]))[0]
        if not len(inside):
            d = (mesh.xy[:, 0] - cen.x) ** 2 + (mesh.xy[:, 1] - cen.y) ** 2
            inside = np.array([int(np.argmin(d))])
        z = 0.0 if me == BOARD_TOP else -thickness
        ent = [("board", (layer, int(k)), float(max(node_a[k], 1e-9)),
                np.array([mesh.xy[k, 0], mesh.xy[k, 1], z])) for k in inside]
        return _End(ent), 0.0
    if me.startswith("part:"):
        return _End([("body", me[5:], 1.0, pos0)]), 0.0
    s = by_path[me]
    if s.vox is None:
        t = thickness_at(s.part, c.axis, (cen.x, cen.y), plane)
        return _End([("x", s.offset, 1.0, pos0)]), 0.5 * t * 1e-3 / max(s.setup.k_w_mk(), 1e-9)
    vs = s.vox
    h = vs.grid.h
    sgn = 1 if lower else -1
    on = (vs.face_normal[:, c.axis] == sgn)
    face_c = vs.centres[vs.face_node, c.axis] + 0.5 * h * sgn
    sel = np.nonzero(on & (np.abs(face_c - plane) <= h))[0]
    pts = vs.centres[vs.face_node[sel]]
    if len(sel):
        inside = shapely.contains_xy(c.region.buffer(0.5 * h), pts[:, u], pts[:, v])
        sel = sel[inside]
    if not len(sel):
        d = ((vs.centres[vs.face_node] - pos0) ** 2).sum(axis=1)
        sel = np.array([int(np.argmin(d))])
    nodes = vs.face_node[sel]
    ent = [("x", s.offset + int(k), 1.0, vs.centres[k]) for k in nodes]
    return _End(ent), 0.0
