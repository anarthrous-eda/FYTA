"""The layered board model: P1 finite elements on each copper layer's sheet.

Every copper layer is a 2D sheet on the shared mesh (:mod:`heta.thermal.mesh`)
with one temperature per node. Its in-plane conductance per square (W/K) is,
triangle by triangle,

    s_e = k_Cu t_Cu c_e + sum over its laminate share of k_xy t

where ``c_e`` is 1 on copper and 0 on bare laminate, and each dielectric ply
is shared half-and-half by the copper layers either side of it (a soldermask
ply wholly by its outer layer). The element matrix is the standard linear
triangle's ``s_e A_e grad(phi_i) . grad(phi_j)``.

Between neighbouring layers the laminate conducts through its thickness:
node ``i`` of layer ``l`` couples to node ``i`` of layer ``l + 1`` with
``A_i / R''`` where ``A_i`` is the node's lumped area and
``R'' = sum t / k_z`` over the plies between them, plus half of each copper
layer's thickness over k_Cu. Plated barrels (vias, through-hole pads) add
``k_Cu A_wall / dz`` between the layers they join, at their node.

The outer faces lose heat to the air by convection and radiation, a Robin
term ``(h_c + h_r,i) A_i`` on the diagonal (lumped). ``h_c`` comes from a
correlation at the face's mean temperature (:mod:`heta.thermal.convection`),
or is entered; ``h_r,i`` is the radiation coefficient linearised at node
``i``'s own temperature. Both depend on the answer, so the solve iterates
(fixed point on the coefficients) until no node moves by more than the
tolerance. Board area under a part's body is not exposed (the part's case
top takes that route instead).

Part bodies (:class:`PartBody`): a body is one isothermal node. It loses heat
from its top (the face's correlation, length area / perimeter) and from its
sides (a vertical plate as tall as the body) by convection and radiation, and
an open underside (standoff above :data:`OPEN_GAP_MM`) by convection only.
The board under a body is shaded: those nodes lose no heat to the air, and are
joined to the body across the air gap instead, ``(k_air / gap + h_r,gap) A``
(:func:`heta.thermal.convection.gap_h`). A two-resistor part's body is its
case node, shading the board but not joined to it across the gap: its
theta_JB is measured with all the junction's heat to the board, including
what crosses from the moulding into the board under it, so a gap path would
count that twice. Any other body (a part without a package model, an
unpowered part) gets a node of its own, joined across the gap.

Parts with a two-resistor model (JESD15-3 style: theta_JC to the case top,
theta_JB to the board) add a junction node and a case node; the junction
couples to the board through the nodes under the part's pads (weighted by
pad area), the case loses heat to the air like a face. Parts without one
put their power straight into the board under their pads.

Units: millimetres for geometry, W/(m K) for conductivity, W/(m^2 K) for h,
watts and kelvin. Temperatures are solved as rises over the ambient.

What it leaves out: conduction through the board edges and convection from
them; the soldermask's own through-thickness resistance (about 1e-4 m^2K/W
for 25 um, small next to 1/h ~ 0.1); the drilled holes' missing laminate;
heat spreading inside a part body beyond its two resistors; temperature
dependence of conductivities.
"""
from __future__ import annotations

import logging
import time
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp

from heta.thermal.convection import (
    FACE_DOWN,
    FACE_UP,
    FACE_VERTICAL,
    FaceCoefficient,
    forced_h,
    gap_h,
    natural_h,
    radiation_h,
)
from heta.thermal.mesh import ThermalMesh

log = logging.getLogger(__name__)

H_NATURAL = "natural"
H_FORCED = "forced"
H_FIXED = "fixed"
BOARD_PATH_PADS = "pads"
BOARD_PATH_EP = "exposed pad"
#: Assumption: a body standing further off the board than this has an open
#: underside (air flows under it) rather than a still air gap. Natural
#: convection in a horizontal layer heated from below sets in at Ra = 1708
#: (Incropera section 9.8), which for a 30 K difference is a gap of about
#: 5 mm; this threshold is set lower, at a typical tall standoff, so a lifted
#: part is not credited with a long conduction path it does not have.
OPEN_GAP_MM = 1.0
#: Assumption: the thinnest gap used under a body (solder joint height), so
#: a body recorded flat on the board is not joined to it by a vanishing gap.
MIN_GAP_MM = 0.05


@dataclass
class SheetLayer:
    """One copper layer's sheet. ``laminate_kt`` is the sum of k_xy t
    (W/K per square) of the laminate share it carries."""
    name: str
    layer_id: int
    copper_t_mm: float
    k_copper: float
    laminate_kt: float


@dataclass
class Face:
    """An outer face's boundary condition.

    ``kind`` is :data:`FACE_UP`, :data:`FACE_DOWN` or :data:`FACE_VERTICAL`;
    ``h_mode`` :data:`H_NATURAL` (correlation), :data:`H_FORCED` (flat
    plate at ``air_speed``) or :data:`H_FIXED` (``h_fixed``);
    ``length_m`` the correlation's length; ``emissivity`` used when
    ``radiation`` is on."""
    kind: str = FACE_UP
    h_mode: str = H_NATURAL
    h_fixed: float = 10.0
    air_speed: float = 0.0
    length_m: float = 0.05
    emissivity: float = 0.9
    radiation: bool = True

    def h_conv(self, t_surface_c: float, t_ambient_c: float,
               length_m: float | None = None) -> FaceCoefficient:
        length = self.length_m if length_m is None else length_m
        if self.h_mode == H_FIXED:
            return FaceCoefficient(self.h_fixed, float("nan"), float("nan"), length,
                                   "entered", False)
        if self.h_mode == H_FORCED:
            return forced_h(self.air_speed, t_surface_c, t_ambient_c, length)
        return natural_h(self.kind, t_surface_c, t_ambient_c, length)


@dataclass
class Barrel:
    """A plated barrel at mesh node ``node`` joining stack layers
    ``top`` .. ``bottom`` (inclusive), with copper wall area ``area_mm2``."""
    node: int
    top: int
    bottom: int
    area_mm2: float
    label: str = ""


@dataclass
class PartThermal:
    """A part's heat input and thermal model.

    ``nodes`` / ``weights``: the mesh nodes under its pads on stack layer
    ``layer`` and their share (sum 1). With ``theta_jb`` and ``theta_jc``
    set the part is a two-resistor model; otherwise its power goes into those
    nodes directly. ``case_area_mm2`` is the case top's area (for the 2R
    model's case-to-air route)."""
    designator: str
    power_w: float
    layer: int
    nodes: np.ndarray
    weights: np.ndarray
    theta_jb: float | None = None
    theta_jc: float | None = None
    case_area_mm2: float = 0.0
    case_emissivity: float = 0.9
    #: Mesh nodes under the part's body and pads (its footprint), for its
    #: heat routes.
    footprint_nodes: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int64))
    #: How the junction reaches the board: through all its pads by theta_JB
    #: (:data:`BOARD_PATH_PADS`) or through its exposed pad by theta_JC
    #: bottom (:data:`BOARD_PATH_EP`; ``theta_jb`` then holds that value).
    board_path: str = "pads"

    @property
    def two_resistor(self) -> bool:
        return self.theta_jb is not None and self.theta_jc is not None


@dataclass
class PartBody:
    """A part's 3D body as one isothermal node.

    ``layer``: the stack layer it sits on; ``top_area_mm2`` / ``side_area_mm2``
    / ``bottom_area_mm2`` the areas open to the air (the bottom only when the
    body stands clear of the board); ``height_mm`` the side's height (its
    convection length); ``perimeter_mm`` the top's perimeter (0: a square's).
    ``shade_nodes`` / ``shade_area_mm2``: the mounting layer's nodes under
    the body and their shaded area, joined to the body across ``gap_mm``
    (0: not joined). ``source`` says where the shape came from."""
    designator: str
    layer: int
    top_area_mm2: float
    side_area_mm2: float = 0.0
    height_mm: float = 0.0
    perimeter_mm: float = 0.0
    bottom_area_mm2: float = 0.0
    gap_mm: float = 0.0
    shade_nodes: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int64))
    shade_area_mm2: np.ndarray = field(default_factory=lambda: np.zeros(0))
    emissivity: float = 0.9
    source: str = ""


@dataclass
class FixedRegion:
    """Nodes of stack layer ``layer`` held at ``t_c`` (a heatsink or chassis
    contact)."""
    name: str
    layer: int
    nodes: np.ndarray
    t_c: float


@dataclass
class PartResult:
    designator: str
    power_w: float
    t_junction_c: float
    t_case_c: float | None
    t_board_c: float
    to_board_w: float
    to_case_w: float
    #: The body's temperature (its case node), and the heat reaching it from
    #: the board across the gap under it (W).
    t_body_c: float | None = None
    gap_w: float = 0.0


@dataclass
class ThermalResult:
    """Steady-state temperatures and heat routes.

    ``t_nodes[l]`` is layer ``l``'s node temperatures (deg C)."""
    t_nodes: np.ndarray
    ambient_c: float
    parts: dict[str, PartResult]
    routes_w: dict[str, float]
    face_h: dict[str, FaceCoefficient]
    face_h_rad_mean: dict[str, float]
    iterations: int
    converged: bool
    power_in_w: float
    balance_error_w: float
    solve_s: float
    method: str
    info: dict = field(default_factory=dict)
    #: Every body's temperature (deg C), powered or not, by designator.
    bodies_c: dict[str, float] = field(default_factory=dict)

    @property
    def t_max_c(self) -> float:
        temps = [float(self.t_nodes.max())] if self.t_nodes.size else []
        temps += [p.t_junction_c for p in self.parts.values()]
        return max(temps) if temps else self.ambient_c


def _solver(a: sp.csr_matrix):
    """``(solve(b), method)`` for the SPD matrix *a*: MKL PARDISO when it is
    installed, as FYPA, else SuperLU."""
    try:
        import pypardiso
        upper = sp.triu(a, format="csr")
        upper.sort_indices()
        ps = pypardiso.PyPardisoSolver(mtype=2)
        ps.factorize(upper)

        def solve(b):
            x = ps.solve(upper, np.asarray(b, dtype=np.float64))
            return np.asarray(x)
        return solve, "pardiso", ps.free_memory
    except Exception:  # noqa: BLE001 - optional accelerator
        import scipy.sparse.linalg as spla
        f = spla.factorized(a.tocsc())
        return f, "superlu", None


@dataclass
class ThermalModel:
    mesh: ThermalMesh
    layers: list[SheetLayer]
    #: ``r_between[l]``: area resistance (m^2 K/W) between layer l and l+1.
    r_between: list[float]
    top: Face
    bottom: Face
    barrels: list[Barrel] = field(default_factory=list)
    parts: list[PartThermal] = field(default_factory=list)
    fixed: list[FixedRegion] = field(default_factory=list)
    #: Part bodies. A two-resistor part without one keeps a top-only case
    #: of ``case_area_mm2``.
    bodies: list[PartBody] = field(default_factory=list)
    #: Extra heat per (layer, node), W (copper Joule heat later).
    node_heat_w: np.ndarray | None = None
    #: Per-triangle share (0..1) of the top / bottom face open to the air.
    top_open: np.ndarray | None = None
    bottom_open: np.ndarray | None = None
    k_copper_barrel: float = 390.0
    _k: sp.csr_matrix | None = None

    # --- sizes -------------------------------------------------------------

    @property
    def n_layers(self) -> int:
        return len(self.layers)

    @property
    def n_board(self) -> int:
        return self.n_layers * self.mesh.n_nodes

    def two_r_parts(self) -> list[PartThermal]:
        return [p for p in self.parts if p.two_resistor]

    def body_nodes(self) -> list[tuple[PartBody, int]]:
        """Every body with its unknown: a two-resistor part's case node, or a
        node of its own after the parts' nodes. A two-resistor part without
        a body gets a top-only one from ``case_area_mm2``, not shading."""
        two_r = {p.designator: k for k, p in enumerate(self.two_r_parts())}
        given = set()
        out: list[tuple[PartBody, int]] = []
        free = self.n_board + 2 * len(two_r)
        for b in self.bodies:
            given.add(b.designator)
            k = two_r.get(b.designator)
            if k is not None:
                out.append((b, self.n_board + 2 * k + 1))
            else:
                out.append((b, free))
                free += 1
        for k, p in enumerate(self.two_r_parts()):
            if p.designator not in given:
                out.append((PartBody(p.designator, p.layer, top_area_mm2=p.case_area_mm2,
                                     emissivity=p.case_emissivity, source="case top"),
                            self.n_board + 2 * k + 1))
        return out

    @property
    def n_unknowns(self) -> int:
        two_r = {p.designator for p in self.two_r_parts()}
        own = sum(1 for b in self.bodies if b.designator not in two_r)
        return self.n_board + 2 * len(two_r) + own

    def _body_air(self, body: PartBody, t_body_c: float, ambient_c: float
                  ) -> tuple[float, float]:
        """``(convection, radiation)`` conductance (W/K) from a body to the
        air at its temperature."""
        face = self.top if body.layer == 0 else self.bottom

        def h(kind: str, length_m: float) -> float:
            if face.h_mode == H_NATURAL:
                return natural_h(kind, t_body_c, ambient_c, length_m).h
            return face.h_conv(t_body_c, ambient_c, length_m=length_m).h

        conv = rad_area = 0.0
        a_top = max(body.top_area_mm2, 0.0) * 1e-6
        if body.top_area_mm2 > 0 or not body.side_area_mm2:
            a_top = max(body.top_area_mm2, 1e-6) * 1e-6
            if face.kind == FACE_VERTICAL:
                length = a_top ** 0.5
            elif body.perimeter_mm > 0:
                length = body.top_area_mm2 / body.perimeter_mm * 1e-3
            else:
                length = a_top ** 0.5 / 4.0
            conv += face.h_conv(t_body_c, ambient_c, length_m=length).h * a_top
            rad_area += a_top
        if body.side_area_mm2 > 0 and body.height_mm > 0:
            a_side = body.side_area_mm2 * 1e-6
            length = (body.height_mm * 1e-3 if face.h_mode == H_NATURAL
                      else max(a_top, 1e-12) ** 0.5)
            conv += h(FACE_VERTICAL, length) * a_side
            rad_area += a_side
        if body.bottom_area_mm2 > 0:
            # Faces the board, not the room: convection only.
            a_bot = body.bottom_area_mm2 * 1e-6
            kind = {FACE_UP: FACE_DOWN, FACE_DOWN: FACE_UP}.get(face.kind, FACE_VERTICAL)
            length = a_bot ** 0.5 if kind == FACE_VERTICAL else a_bot ** 0.5 / 4.0
            conv += h(kind, length) * a_bot
        hr = radiation_h(body.emissivity, t_body_c, ambient_c) if face.radiation else 0.0
        return conv, hr * rad_area

    def _gap_matrix(self, rise: np.ndarray, ambient_c: float,
                    bodies: list[tuple[PartBody, int]]) -> sp.csr_matrix | None:
        """The bodies' gap couplings to the board under them, at the current
        temperatures (the air's conductivity at the gap's mean)."""
        rows, cols, vals = [], [], []
        for b, u in bodies:
            if b.gap_mm <= 0 or not len(b.shade_nodes):
                continue
            face = self.top if b.layer == 0 else self.bottom
            bu = self.uid(b.layer, b.shade_nodes)
            t_mean = ambient_c + 0.5 * (rise[u] + float(np.mean(rise[bu])))
            g = gap_h(max(b.gap_mm, MIN_GAP_MM) * 1e-3, t_mean,
                      face.emissivity, b.emissivity) * b.shade_area_mm2 * 1e-6
            uu = np.full(len(bu), u)
            rows.extend((bu, uu, bu, uu))
            cols.extend((bu, uu, uu, bu))
            vals.extend((g, g, -g, -g))
        if not rows:
            return None
        n = self.n_unknowns
        return sp.coo_matrix((np.concatenate(vals), (np.concatenate(rows),
                                                      np.concatenate(cols))),
                             shape=(n, n)).tocsr()

    def uid(self, layer: int, node) -> np.ndarray:
        return layer * self.mesh.n_nodes + np.asarray(node)

    # --- assembly ----------------------------------------------------------

    def sheet_conductance(self) -> np.ndarray:
        """(L, M) in-plane conductance per square (W/K) of every triangle."""
        s = np.empty((self.n_layers, self.mesh.n_tris))
        for li, lay in enumerate(self.layers):
            s[li] = (lay.k_copper * lay.copper_t_mm * 1e-3 * self.mesh.copper[li]
                     + lay.laminate_kt)
        return s

    def conduction_matrix(self) -> sp.csr_matrix:
        """The temperature-independent part: sheets, layer coupling, barrels
        and the parts' resistors."""
        if self._k is not None:
            return self._k
        m = self.mesh
        n = self.n_unknowns
        nn = m.n_nodes
        p = m.xy[m.tris]
        b = np.stack([p[:, 1, 1] - p[:, 2, 1], p[:, 2, 1] - p[:, 0, 1],
                      p[:, 0, 1] - p[:, 1, 1]], axis=1)
        c = np.stack([p[:, 2, 0] - p[:, 1, 0], p[:, 0, 0] - p[:, 2, 0],
                      p[:, 1, 0] - p[:, 0, 0]], axis=1)
        area = m.tri_area
        local = (b[:, :, None] * b[:, None, :] + c[:, :, None] * c[:, None, :]) \
            / (4.0 * np.maximum(area, 1e-30))[:, None, None]
        s = self.sheet_conductance()
        rows, cols, vals = [], [], []
        ri = np.repeat(m.tris, 3, axis=1)
        ci = np.tile(m.tris, (1, 3))
        for li in range(self.n_layers):
            rows.append((ri + li * nn).ravel())
            cols.append((ci + li * nn).ravel())
            vals.append((local * s[li][:, None, None]).reshape(len(area), 9).ravel())

        def couple(a, bb, g):
            a, bb, g = np.atleast_1d(a), np.atleast_1d(bb), np.atleast_1d(g)
            rows.extend((a, bb, a, bb))
            cols.extend((a, bb, bb, a))
            vals.extend((g, g, -g, -g))

        node_a = m.node_area() * 1e-6       # m^2
        for li in range(self.n_layers - 1):
            g = node_a / max(self.r_between[li], 1e-12)
            couple(self.uid(li, np.arange(nn)), self.uid(li + 1, np.arange(nn)), g)
        for br in self.barrels:
            if br.node < 0 or br.area_mm2 <= 0:
                continue
            for li in range(max(br.top, 0), min(br.bottom, self.n_layers - 1)):
                dz = self.layer_pitch_mm(li)
                g = self.k_copper_barrel * 1e-3 * br.area_mm2 / max(dz, 1e-6)
                couple(self.uid(li, br.node), self.uid(li + 1, br.node), g)
        for k, part in enumerate(self.two_r_parts()):
            j = self.n_board + 2 * k
            cnode = j + 1
            assert part.theta_jb is not None and part.theta_jc is not None
            g_jb = 1.0 / max(part.theta_jb, 1e-9)
            couple(np.full(len(part.nodes), j), self.uid(part.layer, part.nodes),
                   g_jb * part.weights)
            couple(j, cnode, 1.0 / max(part.theta_jc, 1e-9))
        k_mat = sp.coo_matrix((np.concatenate(vals), (np.concatenate(rows),
                                                       np.concatenate(cols))),
                              shape=(n, n)).tocsr()
        k_mat.sum_duplicates()
        self._k = k_mat
        return k_mat

    #: ``pitch_mm[l]``: centre-to-centre distance of copper layers l, l+1,
    #: set by the builder (used for barrels).
    pitch_mm: list[float] = field(default_factory=list)

    def layer_pitch_mm(self, li: int) -> float:
        if li < len(self.pitch_mm):
            return self.pitch_mm[li]
        return 0.5 * (self.layers[li].copper_t_mm + self.layers[li + 1].copper_t_mm)

    def heat_vector(self) -> np.ndarray:
        q = np.zeros(self.n_unknowns)
        if self.node_heat_w is not None:
            q[:self.n_board] += np.asarray(self.node_heat_w, dtype=np.float64).ravel()
        k = 0
        for part in self.parts:
            if part.two_resistor:
                q[self.n_board + 2 * k] += part.power_w
                k += 1
            else:
                np.add.at(q, self.uid(part.layer, part.nodes), part.power_w * part.weights)
        return q

    def face_areas(self) -> tuple[np.ndarray, np.ndarray]:
        """Lumped open area (mm^2) of each node on the top and bottom faces."""
        m = self.mesh
        return m.node_area(self.top_open), m.node_area(self.bottom_open)

    # --- solve -------------------------------------------------------------

    def solve(self, ambient_c: float = 25.0, *, tol_k: float = 1e-3,
              max_iter: int = 60,
              on_step: Callable[[int, float], None] | None = None) -> ThermalResult:
        """Solve the steady state, iterating the temperature-dependent
        convection and radiation until no node moves more than *tol_k*.
        *on_step* is called after each iteration with ``(iteration,
        largest change in K)``; an exception from it (a cancel) ends the
        solve, the factorisation released."""
        t0 = time.perf_counter()
        m = self.mesh
        nn = m.n_nodes
        n = self.n_unknowns
        k_mat = self.conduction_matrix()
        q = self.heat_vector()
        a_top, a_bot = self.face_areas()
        top_layer, bot_layer = 0, self.n_layers - 1
        bodies = self.body_nodes()

        fixed_u = np.zeros(0, dtype=np.int64)
        fixed_t = np.zeros(0)
        if self.fixed:
            fixed_u = np.concatenate([self.uid(f.layer, f.nodes) for f in self.fixed])
            fixed_t = np.concatenate([np.full(len(f.nodes), f.t_c - ambient_c)
                                      for f in self.fixed])
            fixed_u, first = np.unique(fixed_u, return_index=True)
            fixed_t = fixed_t[first]
        free = np.ones(n, dtype=bool)
        free[fixed_u] = False

        rise = np.zeros(n)
        face_h: dict[str, FaceCoefficient] = {}
        h_rad_mean: dict[str, float] = {}
        method = ""
        converged = False
        iterations = 0
        factor: dict = {}
        diag = np.zeros(n)
        a_full = k_mat
        for iterations in range(1, max_iter + 1):  # noqa: B007 - read after the loop
            diag[:] = 0.0
            for name, face, layer, area in (("top", self.top, top_layer, a_top),
                                            ("bottom", self.bottom, bot_layer, a_bot)):
                t_face = ambient_c + rise[self.uid(layer, np.arange(nn))]
                tot = area.sum()
                t_mean = float((t_face * area).sum() / tot) if tot > 0 else ambient_c
                hc = face.h_conv(t_mean, ambient_c)
                face_h[name] = hc
                hr = (radiation_h(face.emissivity, t_face, ambient_c)
                      if face.radiation else np.zeros(nn))
                h_rad_mean[name] = float((hr * area).sum() / tot) if tot > 0 else 0.0
                np.add.at(diag, self.uid(layer, np.arange(nn)), (hc.h + hr) * area * 1e-6)
            for b, u in bodies:
                g_conv, g_rad = self._body_air(b, ambient_c + rise[u], ambient_c)
                diag[u] += g_conv + g_rad
            a_full = (k_mat + sp.diags(diag)).tocsr()
            gap = self._gap_matrix(rise, ambient_c, bodies)
            if gap is not None:
                a_full = (a_full + gap).tocsr()
            a_ff = a_full[free][:, free]
            rhs = q[free]
            if len(fixed_u):
                rhs = rhs - a_full[free][:, fixed_u] @ fixed_t
            new = np.empty(n)
            new[free] = self._solve_step(a_ff, rhs, rise[free], factor, iterations)
            method = factor["method"]
            new[fixed_u] = fixed_t
            change = float(np.max(np.abs(new - rise))) if n else 0.0
            rise = new
            if on_step is not None:
                try:
                    on_step(iterations, change)
                except BaseException:
                    if factor.get("release") is not None:
                        factor["release"]()
                    raise
            if change < tol_k:
                converged = True
                break

        if factor.get("release") is not None:
            factor["release"]()
        # Heat routes, with the coefficients the last solve used (consistent
        # with its temperatures to within the tolerance).
        routes: dict[str, float] = {}
        for name, face, layer, area in (("top", self.top, top_layer, a_top),
                                        ("bottom", self.bottom, bot_layer, a_bot)):
            r = rise[self.uid(layer, np.arange(nn))]
            t_face = ambient_c + r
            hc = face_h[name].h
            hr = (radiation_h(face.emissivity, t_face, ambient_c)
                  if face.radiation else np.zeros(nn))
            routes[f"{name} convection"] = float((hc * area * 1e-6 * r).sum())
            routes[f"{name} radiation"] = float((hr * area * 1e-6 * r).sum())
        parts_out: dict[str, PartResult] = {}
        case_conv = case_rad = 0.0
        bodies_c: dict[str, float] = {}
        gap_w: dict[str, float] = {}
        gap = self._gap_matrix(rise, ambient_c, bodies)
        gap_flow = gap @ rise if gap is not None else None
        for b, u in bodies:
            tb = ambient_c + float(rise[u])
            g_conv, g_rad = self._body_air(b, tb, ambient_c)
            case_conv += g_conv * rise[u]
            case_rad += g_rad * rise[u]
            bodies_c[b.designator] = tb
            # Heat into the body across the gap: minus the body row's flow.
            gap_w[b.designator] = (float(-gap_flow[u]) if gap_flow is not None
                                   and b.gap_mm > 0 and len(b.shade_nodes) else 0.0)
        k2 = 0
        for part in self.parts:
            board_t = ambient_c + float((rise[self.uid(part.layer, part.nodes)]
                                         * part.weights).sum())
            if part.two_resistor:
                assert part.theta_jb is not None and part.theta_jc is not None
                tj = ambient_c + rise[self.n_board + 2 * k2]
                tc = ambient_c + rise[self.n_board + 2 * k2 + 1]
                to_case = (tj - tc) / part.theta_jc
                parts_out[part.designator] = PartResult(
                    part.designator, part.power_w, float(tj), float(tc), board_t,
                    to_board_w=float(part.power_w - to_case), to_case_w=float(to_case),
                    t_body_c=float(tc), gap_w=gap_w.get(part.designator, 0.0))
                k2 += 1
            else:
                parts_out[part.designator] = PartResult(
                    part.designator, part.power_w, board_t, None, board_t,
                    to_board_w=part.power_w, to_case_w=0.0,
                    t_body_c=bodies_c.get(part.designator),
                    gap_w=gap_w.get(part.designator, 0.0))
        if bodies:
            routes["part case convection"] = float(case_conv)
            routes["part case radiation"] = float(case_rad)
        if len(fixed_u):
            # A fixed node's equation is A theta = q + R, R the heat the
            # region puts in; what it takes out is -R. Its own convection is
            # already in the face routes (A includes it).
            residual = a_full @ rise - q
            routes["fixed regions"] = float(-residual[fixed_u].sum())
        power_in = float(q.sum())
        balance = power_in - sum(routes.values())
        t_nodes = ambient_c + rise[:self.n_board].reshape(self.n_layers, nn)
        solve_s = time.perf_counter() - t0
        log.info("Thermal solve: %d unknowns, %d iteration(s), %.2f s (%s); "
                 "%.3g W in, balance error %.2g W", n, iterations, solve_s, method,
                 power_in, balance)
        return ThermalResult(
            t_nodes=t_nodes, ambient_c=ambient_c, parts=parts_out, routes_w=routes,
            face_h=face_h, face_h_rad_mean=h_rad_mean, iterations=iterations,
            converged=converged, power_in_w=power_in, balance_error_w=balance,
            solve_s=solve_s, method=method,
            info={"unknowns": n, "nodes": nn, "layers": self.n_layers,
                  "triangles": m.n_tris}, bodies_c=bodies_c)

    @staticmethod
    def _solve_step(a: sp.csr_matrix, b: np.ndarray, x0: np.ndarray, factor: dict,
                    iteration: int) -> np.ndarray:
        """One solve of the coefficient iteration.

        Only the diagonal (the face coefficients) changes between iterations,
        and less each time, so the matrix is factorised on the first two
        iterations and then reused as the preconditioner of a conjugate-
        gradient solve, which then takes a few back-substitutions instead of a
        new factorisation. Falls back to a fresh factorisation if CG stalls."""
        import scipy.sparse.linalg as spla

        if iteration > 2 and factor.get("solve") is not None:
            solve = factor["solve"]

            class _Factor(spla.LinearOperator):
                def __init__(self) -> None:
                    super().__init__(np.dtype(np.float64), a.shape)

                def _matvec(self, x):
                    return solve(x)

            prec = _Factor()
            x, status = spla.cg(a, b, x0=x0, M=prec, rtol=1e-12, atol=0.0, maxiter=50)
            if status == 0:
                factor["cg"] = factor.get("cg", 0) + 1
                return np.asarray(x)
        if factor.get("release") is not None:
            factor["release"]()
        solve, method, release = _solver(a)
        factor.update(solve=solve, method=method, release=release)
        return np.asarray(solve(b))

    # --- a part's heat routes -------------------------------------------------

    def part_routes(self, result: ThermalResult, part: PartThermal) -> dict[str, float]:
        """Where a part's heat goes (W), from the solved temperatures:

        * ``case to air``: off the part's body (its case): what reaches it
          through theta_JC (two-resistor parts) and across the gap from the
          board under it;
        * ``vias``: down (or up) the plated barrels inside its footprint to
          the next copper layer;
        * ``laminate``: through the laminate under its footprint to the next
          copper layer;
        * ``board face to air``: off the board's own open face inside the
          footprint;
        * ``sideways``: out of the footprint in the mounting layer (the rest).

        These are the *net* flows across the footprint's boundary: a
        neighbouring part's heat passing through it mixes in, so they add up
        to the part's power only when it is the one heating that area."""
        pr = result.parts[part.designator]
        out = {"case to air": float(pr.to_case_w + pr.gap_w), "vias": 0.0,
               "laminate": 0.0, "board face to air": 0.0}
        foot = np.asarray(part.footprint_nodes, dtype=np.int64)
        li = part.layer
        t = result.t_nodes
        amb = result.ambient_c
        if foot.size:
            if self.n_layers > 1:
                other = li + 1 if li == 0 else li - 1
                lo = min(li, other)
                node_a = self.mesh.node_area() * 1e-6
                g = node_a[foot] / max(self.r_between[lo], 1e-12)
                out["laminate"] = float((g * (t[li][foot] - t[other][foot])).sum())
                in_foot = set(foot.tolist())
                via = 0.0
                for br in self.barrels:
                    if br.node in in_foot and br.top <= lo and br.bottom >= lo + 1:
                        gb = (self.k_copper_barrel * 1e-3 * br.area_mm2
                              / max(self.layer_pitch_mm(lo), 1e-6))
                        via += gb * (t[li][br.node] - t[other][br.node])
                out["vias"] = float(via)
            name, face = (("top", self.top) if li == 0 else ("bottom", self.bottom))
            a_open = self.face_areas()[0 if li == 0 else 1][foot] * 1e-6
            tf = t[li][foot]
            hc = result.face_h[name].h if name in result.face_h else 0.0
            hr = (radiation_h(face.emissivity, tf, amb) if face.radiation
                  else np.zeros(len(foot)))
            out["board face to air"] = float(((hc + hr) * a_open * (tf - amb)).sum())
        out["sideways"] = float(pr.to_board_w - pr.gap_w - out["vias"] - out["laminate"]
                                - out["board face to air"])
        return out

    # --- derived fields -----------------------------------------------------

    def heat_flow_density(self, result: ThermalResult) -> np.ndarray:
        """(L, N) in-plane heat flow per unit width (W/m) at each node: the
        triangles' ``s_e |grad T|`` averaged onto their nodes, area-weighted."""
        m = self.mesh
        p = m.xy[m.tris]
        area = np.maximum(m.tri_area, 1e-30)
        b = np.stack([p[:, 1, 1] - p[:, 2, 1], p[:, 2, 1] - p[:, 0, 1],
                      p[:, 0, 1] - p[:, 1, 1]], axis=1)
        c = np.stack([p[:, 2, 0] - p[:, 1, 0], p[:, 0, 0] - p[:, 2, 0],
                      p[:, 1, 0] - p[:, 0, 0]], axis=1)
        s = self.sheet_conductance()
        out = np.zeros((self.n_layers, m.n_nodes))
        w = m.node_area()
        for li in range(self.n_layers):
            t = result.t_nodes[li][m.tris]
            gx = (b * t).sum(axis=1) / (2 * area)       # K/mm
            gy = (c * t).sum(axis=1) / (2 * area)
            q = s[li] * np.hypot(gx, gy) * 1e3          # W/m
            acc = np.zeros(m.n_nodes)
            for k in range(3):
                np.add.at(acc, m.tris[:, k], q * area / 3.0)
            out[li] = acc / np.maximum(w, 1e-30)
        return out

    def power_density(self) -> np.ndarray:
        """(L, N) heat input per area (W/m^2) at each node, from the parts
        put into the board directly and through their theta_JB."""
        q = np.zeros((self.n_layers, self.mesh.n_nodes))
        for part in self.parts:
            np.add.at(q[part.layer], part.nodes, part.power_w * part.weights)
        if self.node_heat_w is not None:
            q += np.asarray(self.node_heat_w).reshape(q.shape)
        a = np.maximum(self.mesh.node_area(), 1e-30) * 1e-6
        return q / a[None, :]


__all__ = ["BOARD_PATH_EP", "BOARD_PATH_PADS", "FACE_DOWN", "FACE_UP", "FACE_VERTICAL",
           "Barrel", "Face", "FixedRegion",
           "H_FIXED", "H_FORCED", "H_NATURAL", "PartResult", "PartThermal",
           "SheetLayer", "ThermalModel", "ThermalResult"]
