"""Solved air coupled to the board model: FYTA's board (copper, vias,
parts) stays the finite-element model it is; the air round it is solved
(:mod:`fyta.cfd.fv3d`), and the two exchange what each knows best.

**The exchange** (Dirichlet-Robin, the usual way to couple a solid solver
to an air solver):

1. The board model solves (the correlations' coefficients the first time).
2. The air is solved with every solid's surface held at the board model's
   temperatures: the board's top cells at the top face's, its bottom cells
   at the bottom face's, each part's body at its own.
3. Each surface patch of the air solve gives back its conductance to the
   air cell beside it, K (W/K), and that cell's temperature, T_a: exactly
   the heat the air solve carried away is K (T_surface - T_a).
4. The board model takes those as each node's coefficient (K over the
   patch's area) and local air (:attr:`fyta.thermal.fem.Face.solved_h`,
   ``solved_air_rise``; a body's ``solved_g``), and solves again.
5. Until no surface moves by more than the tolerance.

The air solve carries the convection of the board's two faces, the parts'
bodies and the heatsinks (fins resolved); each node of the board's faces
radiates to what it sees through the grid (:mod:`fyta.cfd.radiation`); the
board's edges keep their correlations.

The grid is the air region's (:mod:`fyta.cfd.region`), built round the
board and the bodies by :mod:`fyta.cfd.mesh`. Its walls are held at the
enclosure's inner-wall temperature from the correlations' box (a wall's own
heat balance comes later), its open faces at the room's air.

**Forced air** (:func:`forced_faces`): the side the air comes from is an
inlet at the Conditions tab's speed (or its volume flow over the side's
area), the opposite side open. A fan's flow is found as it runs: each
exchange measures the pressure the air solve needs to push the present flow
through (the inlet's mean static pressure over the outlet's), takes the
system's square law through that point, and moves half-way to where it meets
the fan's curve.
"""
from __future__ import annotations

import logging
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field

import numpy as np

from fyta.cfd import fv3d, mesh
from fyta.cfd.fv2d import Fluid
from fyta.cfd.geometry import board_solids
from fyta.cfd.region import WALL, AirRegion, envelope_of, gravity, region_for

log = logging.getLogger(__name__)

#: A solid held at a temperature in the air solve conducts this well
#: (W/m K), so its cells' temperature is its surface's.
K_HELD = 1.0e4
#: The coupling stops when no surface moves by more than this (K) between
#: two exchanges and the air has converged; else after this many air
#: iterations in all.
COUPLE_TOL_K = 0.05
AIR_ITER_MAX = 3000
#: Air iterations between two exchanges: the air and the board converge
#: together, neither waiting for the other.
EXCHANGE_EVERY = 50
#: Each exchanged value moves this share of the way to its new value (damps
#: the coupling's swing).
EXCHANGE_RELAX = 0.5
G = 9.80665


class AirDiverged(RuntimeError):
    """The air solve blew up even with gentler relaxation."""


@dataclass
class AirSolution:
    """The solved air kept with a run, for the views and the report."""
    grid: mesh.Grid3D                 # mm, board frame
    region: AirRegion
    case: fv3d.Case3D
    result: fv3d.Result3D
    exchanges: int
    history_k: list[float] = field(default_factory=list)
    air_iterations: int = 0
    seconds: float = 0.0

    @property
    def t_air_c(self) -> np.ndarray:
        return self.result.T

    def describe(self) -> str:
        g = self.grid
        air = self.result.T[g.owner < 0]
        return (f"Solved air: {g.n_cells:,} cells ({g.n_air:,} air), {self.exchanges} "
                f"exchanges with the board model ({self.air_iterations} air iterations, "
                f"{self.seconds:.0f} s); the air {float(air.min()):.1f} - "
                f"{float(air.max()):.1f} C.")


def sink_field(sol: AirSolution, designator: str, points_mm: np.ndarray) -> np.ndarray | None:
    """A solved sink's temperature (C) at *points_mm* (k, 3) on its surface
    (the board's frame): the sink's own cell beside each point. None when
    the sink is not in the grid. Points on a face between a sink cell and
    an air cell take the sink's."""
    names = [x.name for x in sol.grid.solids]
    key = f"sink:{designator}"
    if key not in names:
        return None
    k_s = names.index(key)
    g = sol.grid
    pts = np.asarray(points_mm, float)
    out = np.full(len(pts), np.nan)
    eps = 1e-6
    for dx in (-eps, eps):
        for dy in (-eps, eps):
            for dz in (-eps, eps):
                i = np.clip(np.searchsorted(g.xf, pts[:, 0] + dx) - 1, 0, g.shape[0] - 1)
                j = np.clip(np.searchsorted(g.yf, pts[:, 1] + dy) - 1, 0, g.shape[1] - 1)
                k = np.clip(np.searchsorted(g.zf, pts[:, 2] + dz) - 1, 0, g.shape[2] - 1)
                hit = np.isnan(out) & (g.owner[i, j, k] == k_s)
                out[hit] = sol.result.T[i[hit], j[hit], k[hit]]
    return None if np.all(np.isnan(out)) else out


def _node_interpolator(xy: np.ndarray, values: np.ndarray):
    """f(x, y) -> the board model's nodal values, linear on its own
    triangulation's hull, the nearest node outside it."""
    from scipy.interpolate import LinearNDInterpolator, NearestNDInterpolator
    lin = LinearNDInterpolator(xy, values)
    near = NearestNDInterpolator(xy, values)

    def f(x: np.ndarray, y: np.ndarray) -> np.ndarray:
        v = lin(x, y)
        bad = ~np.isfinite(v)
        if bad.any():
            v[bad] = near(x[bad], y[bad])
        return v
    return f


@dataclass
class _Patches:
    """Every face between a held solid cell and an air cell: the solid
    cell, the air cell, the face's area (m^2) and the conductance K (W/K)
    between the solid's surface and the air cell's centre."""
    solid: np.ndarray        # (n, 3) int
    air: np.ndarray          # (n, 3) int
    axis: np.ndarray         # (n,) the face's normal axis
    up: np.ndarray           # (n,) bool: the air is on the solid's high side
    area: np.ndarray
    k: np.ndarray


def _patches(case: fv3d.Case3D) -> _Patches:
    """As :func:`fv3d._energy` computes them (harmonic mean of the two half
    cells; the held solid's half is all but nothing)."""
    d = [np.diff(case.xf), np.diff(case.yf), np.diff(case.zf)]
    solid = case.solid
    out = {k: [] for k in ("solid", "air", "axis", "up", "area", "k")}
    for ax in range(3):
        a = [slice(None)] * 3
        b = [slice(None)] * 3
        a[ax] = slice(None, -1)
        b[ax] = slice(1, None)
        s_lo, s_hi = solid[tuple(a)], solid[tuple(b)]
        for up in (True, False):
            m = (s_lo & ~s_hi) if up else (~s_lo & s_hi)
            idx = np.argwhere(m)
            if not len(idx):
                continue
            lo_cell = idx.copy()
            hi_cell = idx.copy()
            hi_cell[:, ax] += 1
            sc, ac = (lo_cell, hi_cell) if up else (hi_cell, lo_cell)
            o1, o2 = (x for x in range(3) if x != ax)
            area = d[o1][sc[:, o1]] * d[o2][sc[:, o2]]
            hs = 0.5 * d[ax][sc[:, ax]]
            ha = 0.5 * d[ax][ac[:, ax]]
            ks = case.k[tuple(sc.T)]
            ka = case.k[tuple(ac.T)]
            out["solid"].append(sc)
            out["air"].append(ac)
            out["axis"].append(np.full(len(sc), ax))
            out["up"].append(np.full(len(sc), up))
            out["area"].append(area)
            out["k"].append(area / (hs / ks + ha / ka))
    if not out["solid"]:
        z = np.zeros(0)
        return _Patches(np.zeros((0, 3), int), np.zeros((0, 3), int), z.astype(int),
                        z.astype(bool), z, z)
    return _Patches(*(np.concatenate(out[k]) for k in
                      ("solid", "air", "axis", "up", "area", "k")))


#: The region's sides in fv3d's order (west east south north bottom top).
_FV_ORDER = ("left", "right", "front", "back", "below", "above")


def forced_faces(region: AirRegion, settings) -> tuple[str | None, str | None]:
    """``(the inlet side, the outlet side)`` for forced air: a side the
    region marks as air in; else, with forced air on the Conditions tab, the
    side the flow comes from (its direction in the board's plane, to the
    nearest axis) and the opposite one. ``(None, None)``: still air."""
    marked = [s for s in _FV_ORDER if region.face(s) == "inlet"]
    opposite = {"left": "right", "right": "left", "front": "back", "back": "front",
                "below": "above", "above": "below"}
    if marked:
        return marked[0], opposite[marked[0]]
    if getattr(settings, "h_mode", "natural") != "forced":
        return None, None
    import math as _m
    a = _m.radians(float(settings.flow_angle_deg))
    cx, cy = _m.cos(a), _m.sin(a)
    if abs(cx) >= abs(cy):
        inlet = "left" if cx > 0 else "right"
    else:
        inlet = "front" if cy > 0 else "back"
    return inlet, opposite[inlet]


def inlet_speed(grid: mesh.Grid3D, inlet: str, settings) -> float:
    """The air's speed in (m/s): the Conditions tab's speed, or its volume
    flow (a volume, or a fan's operating point on the correlations' system
    curve to start from) over the inlet side's area."""
    q = settings.flow_m3_h
    if q is None:
        return float(settings.air_speed_m_s)
    ax = _FV_ORDER.index(inlet) // 2
    ext = [grid.xf[-1] - grid.xf[0], grid.yf[-1] - grid.yf[0], grid.zf[-1] - grid.zf[0]]
    o1, o2 = (a for a in range(3) if a != ax)
    area = ext[o1] * ext[o2] * 1e-6
    return float(q) / 3600.0 / max(area, 1e-9)


def _fan_step(case, grid, air, inlet: str, settings, q_m3_h: float, say) -> float:
    """The fan's flow moved half-way to where its curve meets the system's
    square law through the present (flow, pressure); the inlet's speed set
    to it. Returns the new flow (m^3/h)."""
    from fyta.fans import operating_point
    f = _FV_ORDER.index(inlet)
    ax, hi = f // 2, f % 2 == 1
    idx: list[slice | int] = [slice(None)] * 3
    idx[ax] = -1 if hi else 0
    dp = float(np.mean(air.p[tuple(idx)]))        # over the outlet's 0
    if q_m3_h <= 0 or dp <= 0:
        return q_m3_h
    op = operating_point(settings.fan_curve, dp, q_m3_h)
    if op is None:
        return q_m3_h
    q_new = q_m3_h + 0.5 * (op.flow_m3_h - q_m3_h)
    ext = [grid.xf[-1] - grid.xf[0], grid.yf[-1] - grid.yf[0], grid.zf[-1] - grid.zf[0]]
    o1, o2 = (a for a in range(3) if a != ax)
    area = ext[o1] * ext[o2] * 1e-6
    case.sides[f].vn[:] = q_new / 3600.0 / max(area, 1e-9)
    say(f"fan: {q_new:.3g} m3/h against {dp:.3g} Pa")
    return q_new


def build_air_case(grid: mesh.Grid3D, region: AirRegion, settings, *, ambient_c: float,
                   wall_c: float | None) -> fv3d.Case3D:
    """The air solve on *grid* (mm, converted to m): FYTA's air at the
    ambient, gravity by the board's orientation, the region's faces."""
    from fyta.thermal.convection import pressure_ratio
    gv = gravity(settings.orientation)
    fl = Fluid.air(ambient_c, g=tuple(G * c for c in gv),
                   p_ratio=pressure_ratio(settings.altitude_m))
    xf, yf, zf = (np.asarray(f, float) * 1e-3 for f in (grid.xf, grid.yf, grid.zf))
    shape = grid.shape
    inlet, outlet = forced_faces(region, settings)
    speed = inlet_speed(grid, inlet, settings) if inlet is not None else 0.0
    sides = []
    for f, name in enumerate(_FV_ORDER):
        ax = f // 2
        sh = tuple(shape[b] for b in range(3) if b != ax)
        kind = region.face(name)
        if name == inlet:
            sides.append(fv3d.Side3D.uniform(sh, fv3d.INLET, vn=speed, t=ambient_c))
        elif name == outlet:
            sides.append(fv3d.Side3D.uniform(sh, fv3d.OPENING, t=ambient_c))
        elif kind == WALL:
            sides.append(fv3d.Side3D.uniform(sh, fv3d.WALL,
                                             t=ambient_c if wall_c is None else wall_c,
                                             t_fixed=True))
        else:
            # OPENING (and a second side marked air in: open).
            sides.append(fv3d.Side3D.uniform(sh, fv3d.OPENING, t=ambient_c))
    cs = fv3d.Case3D(xf, yf, zf, fl, sides)
    held = grid.owner >= 0
    cs.solid = held.copy()
    cs.k = np.where(held, K_HELD, fl.k)
    cs.tfix = np.full(shape, np.nan)
    return cs


def _room_coefficients(model, result, ambient_c: float) -> None:
    """The coefficients shown and reported, as the correlations' are: to the
    room's air. The exchange's own (to the air cell beside each node) depend
    on the grid; the heat they carry does not, and ``q / (T - T_room)`` is
    the figure an engineer expects. Where a node is within 0.05 K of the
    room it is 0 (no figure)."""
    from fyta.thermal.convection import FaceCoefficient
    area = model.mesh.node_area()
    for layer, name, face in ((0, "top", model.top),
                              (model.n_layers - 1, "bottom", model.bottom)):
        if face.solved_h is None or face.solved_air_rise is None:
            continue
        t = result.t_nodes[layer]
        dt = t - ambient_c
        q = np.asarray(face.solved_h) * (dt - np.asarray(face.solved_air_rise))   # W/m^2
        h_room = np.where(np.abs(dt) > 0.05, q / np.where(np.abs(dt) > 0.05, dt, 1.0), 0.0)
        result.h_nodes[name] = h_room
        on = (np.asarray(face.solved_h) > 0) & (np.abs(dt) > 0.05)
        mean = float((h_room * area)[on].sum() / max(float(area[on].sum()), 1e-30)) \
            if on.any() else 0.0
        result.face_h[name] = FaceCoefficient(mean, float("nan"), float("nan"),
                                              face.length_m, "solved air, to the room's air "
                                              "(area mean)", False)


def solve_coupled(model, settings, board, outline, bodies: Mapping, *, ambient_c: float,
                  sinks: Mapping | None = None, sink_models: Mapping | None = None,
                  t_surround_c: float | None = None, wall_c: float | None = None,
                  tol_k: float = 1e-3, couple_tol_k: float = COUPLE_TOL_K,
                  air_iter_max: int = AIR_ITER_MAX, every: int = EXCHANGE_EVERY,
                  relax: float = EXCHANGE_RELAX, fine_mm: float | None = None,
                  max_mm: float | None = None,
                  on_step: Callable[[int, float], None] | None = None,
                  detail: Callable[[str], None] | None = None,
                  check: Callable[[], None] | None = None):
    """``(the board model's result, AirSolution)``: *model* solved with the
    air round it solved (module doc). *bodies*: designator -> the parts'
    :class:`fyta.bodies.BodyShape` (the solids the air flows round)."""
    t0 = time.perf_counter()
    say = detail or (lambda _s: None)
    result = model.solve(ambient_c, tol_k=tol_k, t_surround_c=t_surround_c)
    env = envelope_of(board, outline)
    region = region_for(settings, env)
    lo, hi = region.bounds(env)
    t = env.thickness
    solids = board_solids(outline, t, bodies, sinks)
    walls = tuple(region.face(s) == WALL for s in
                  ("left", "right", "front", "back", "above", "below"))
    fine = fine_mm if fine_mm is not None else float(getattr(settings, "air_fine_mm", 2.0))
    coarse = max_mm if max_mm is not None else float(getattr(settings, "air_max_mm", 8.0))
    grid = mesh.build(lo, hi, solids, fine_mm=fine, max_mm=coarse, walls=walls)
    say(f"Air grid: {grid.shape[0]} x {grid.shape[1]} x {grid.shape[2]} = "
        f"{grid.n_cells:,} cells, {grid.n_air:,} of them air")
    case = build_air_case(grid, region, settings, ambient_c=ambient_c, wall_c=wall_c)
    case.zone = np.where(grid.owner >= 0, grid.owner, -1).astype(np.int64)
    # Conducting heatsinks (a generated or STEP sink; a rated one stays a
    # node): their cells conduct at the sink's own k, the heat coming in
    # through the base cells that sit on the part.
    from fyta.heatsinks import KIND_RATED
    conducting: dict[int, tuple[str, np.ndarray, float]] = {}
    for k_s, n in enumerate(s.name for s in grid.solids):
        if not n.startswith("sink:"):
            continue
        des = n.split(":", 1)[1]
        hs = (sink_models or {}).get(des)
        if hs is None or hs.kind == KIND_RATED:
            continue
        m = grid.owner == k_s
        case.k[m] = hs.k()
        below = np.zeros_like(m)
        sp = (sinks or {}).get(des)
        down = -1 if sp is None or not sp.bottom else 1
        nb = np.roll(grid.owner, -down, axis=2)        # the cell the base sits on
        if down == -1:
            nb[:, :, 0] = -1
        else:
            nb[:, :, -1] = -1
        below = m & (nb >= 0) & (nb != k_s)
        vol = np.einsum("i,j,k->ijk", np.diff(grid.xf), np.diff(grid.yf), np.diff(grid.zf))
        v_contact = float(vol[below].sum()) * 1e-9          # m^3
        if v_contact > 0:
            conducting[k_s] = (des, below, v_contact)
    patches = _patches(case)
    xc, yc, zc = (0.5 * (f[1:] + f[:-1]) for f in (grid.xf, grid.yf, grid.zf))
    names = [s.name for s in grid.solids]
    owner = grid.owner
    board_k = names.index("board") if "board" in names else -1
    # The board's cells: their face (top half -> top face) and plan position.
    board_cells = np.argwhere(owner == board_k) if board_k >= 0 else np.zeros((0, 3), int)
    on_top = zc[board_cells[:, 2]] > -0.5 * t
    body_of = {k: n.split(":", 1)[1] for k, n in enumerate(names) if n.startswith("body:")}
    sink_of = {k: n.split(":", 1)[1] for k, n in enumerate(names) if n.startswith("sink:")}
    fem_bodies = {b.designator: b for b in model.bodies}
    fem_sinks = {s.designator: s for s in model.sinks}
    n_layers = model.n_layers
    xy = model.mesh.xy
    # Each board-model node's column in the grid.
    ci = np.clip(np.searchsorted(grid.xf, xy[:, 0]) - 1, 0, grid.shape[0] - 1)
    cj = np.clip(np.searchsorted(grid.yf, xy[:, 1]) - 1, 0, grid.shape[1] - 1)
    # The board's top and bottom patches by column: those whose solid cell
    # is the board's and whose air is straight above (top) or below.
    pb = owner[tuple(patches.solid.T)] == board_k
    top_p = pb & (patches.axis == 2) & patches.up
    bot_p = pb & (patches.axis == 2) & ~patches.up
    # Radiation by view factor (fyta.cfd.radiation): from each board patch,
    # what it sees; the sides as walls (their temperature) or open (the
    # room's surroundings).
    rad = bool(getattr(settings, "radiation", True))
    t_open = ambient_c if t_surround_c is None else float(t_surround_c)
    t_wall = ambient_c if wall_c is None else float(wall_c)
    side_c = [t_wall if region.face(sd) == WALL else t_open for sd in _FV_ORDER]
    rad_starts = {}
    for name, sel, up in (("top", top_p, True), ("bottom", bot_p, False)):
        sc = patches.solid[sel]
        z = (grid.zf[sc[:, 2] + 1] + 1e-6) if up else (grid.zf[sc[:, 2]] - 1e-6)
        rad_starts[name] = (sc, np.column_stack([xc[sc[:, 0]], yc[sc[:, 1]], z]), up)
    air_res = None
    history: list[float] = []
    air_its = 0
    exchanges = 0

    def blend(old, new):
        if old is None:
            return new
        return old + relax * (np.asarray(new) - np.asarray(old))

    air_iter_max = int(getattr(settings, "air_max_iterations", air_iter_max) or air_iter_max)
    max_exchanges = max(1, air_iter_max // max(every, 1))
    inlet, _outlet = forced_faces(region, settings)
    fan = (inlet is not None and getattr(settings, "air_input", "") == "fan"
           and len(getattr(settings, "fan_curve", [])) >= 2)
    fan_q = float(settings.flow_m3_h or 0.0) if fan else 0.0
    alpha_u = 0.7
    turbulence = str(getattr(settings, "air_turbulence", "laminar"))
    for exchanges in range(1, max_exchanges + 1):
        # 2. The solids held at the board model's temperatures.
        tfix = np.full(grid.shape, np.nan)
        if len(board_cells):
            f_top = _node_interpolator(xy, result.t_nodes[0])
            f_bot = _node_interpolator(xy, result.t_nodes[n_layers - 1])
            px, py = xc[board_cells[:, 0]], yc[board_cells[:, 1]]
            vals = np.where(on_top, f_top(px, py), f_bot(px, py))
            tfix[tuple(board_cells.T)] = vals
        for k, des in body_of.items():
            tb = result.bodies_c.get(des)
            m = owner == k
            if tb is None:
                # No body node (a part the board model does not give one):
                # the board's temperature under it, as the solids' default.
                tb = float(np.nanmean(tfix[owner == board_k])) if board_k >= 0 else ambient_c
            tfix[m] = tb
        q = np.zeros(grid.shape)
        for k, des in sink_of.items():
            sr = result.sinks.get(des)
            if k in conducting:
                # Its own field: the heat it gives the air comes in at the base.
                sn = fem_sinks.get(des)
                if sn is not None and sn.solved_g is not None and sr is not None:
                    q_conv = sn.solved_g * (sr.t_c - ambient_c)
                else:
                    q_conv = 0.85 * (sr.heat_w if sr is not None else 0.0)
                _d, contact, v_c = conducting[k]
                q[contact] = max(q_conv, 0.0) / v_c
                continue
            tfix[owner == k] = sr.t_c if sr is not None else ambient_c
        case.tfix = tfix
        case.q = q
        stop = (lambda: (check(), False)[1]) if check else None
        new_air = fv3d.solve(case, max_iter=every, tol=1e-5, init=air_res, alpha_u=alpha_u,
                             should_stop=stop, turbulence=turbulence)
        if not np.isfinite(new_air.T).all():
            # Diverged: back to the last good state, gentler from now on.
            alpha_u *= 0.6
            say(f"The air diverged; again from the last good state with momentum relaxed to "
                f"{alpha_u:.2f}")
            if alpha_u < 0.2:
                raise AirDiverged("The solved air diverged. A coarser grid (Conditions: Air "
                                  "model) or the correlations will run.")
            new_air = fv3d.solve(case, max_iter=every, tol=1e-5, init=air_res, alpha_u=alpha_u,
                                 should_stop=stop, turbulence=turbulence)
            if not np.isfinite(new_air.T).all():
                raise AirDiverged("The solved air diverged. A coarser grid (Conditions: Air "
                                  "model) or the correlations will run.")
        air_res = new_air
        if fan and inlet is not None:
            fan_q = _fan_step(case, grid, air_res, inlet, settings, fan_q, say)
        air_its += air_res.iterations
        # 3. Each patch's conductance and air temperature.
        t_air = air_res.T[tuple(patches.air.T)]
        # 4. To the board model: per column, then per node.
        nn = model.mesh.n_nodes
        for face, sel in ((model.top, top_p), (model.bottom, bot_p)):
            kk = np.zeros(grid.shape[:2])
            ka = np.zeros(grid.shape[:2])
            aa = np.zeros(grid.shape[:2])
            s = patches.solid[sel]
            np.add.at(kk, (s[:, 0], s[:, 1]), patches.k[sel])
            np.add.at(ka, (s[:, 0], s[:, 1]), patches.k[sel] * t_air[sel])
            np.add.at(aa, (s[:, 0], s[:, 1]), patches.area[sel])
            h_col = np.where(aa > 0, kk / np.maximum(aa, 1e-30), 0.0)
            a_col = np.where(kk > 0, ka / np.maximum(kk, 1e-30), ambient_c)
            face.solved_h = blend(face.solved_h, h_col[ci, cj])
            face.solved_air_rise = blend(face.solved_air_rise, a_col[ci, cj] - ambient_c)
            assert len(face.solved_h) == nn
        if rad:
            from fyta.cfd import radiation
            # what each solid cell is at: held, or (a conducting sink) solved
            t_cells = np.where(owner >= 0, air_res.T, np.nan)
            for name, face in (("top", model.top), ("bottom", model.bottom)):
                sc, starts, up = rad_starts[name]
                if not len(sc):
                    continue
                seen = radiation.surroundings(grid, t_cells, starts, up, side_c)
                col = np.full(grid.shape[:2], np.nan)
                col[sc[:, 0], sc[:, 1]] = seen
                per_node = col[ci, cj]
                fallback = t_open if face.t_surround_c is None else float(face.t_surround_c)
                face.solved_t_sur = np.where(np.isfinite(per_node), per_node, fallback)
        so = owner[tuple(patches.solid.T)]
        for k, des in body_of.items():
            b = fem_bodies.get(des)
            if b is None:
                continue
            sel = so == k
            g_sum = float(patches.k[sel].sum())
            rise = (float((patches.k[sel] * t_air[sel]).sum()) / g_sum - ambient_c
                    if g_sum > 0 else 0.0)
            b.solved_g = float(blend(b.solved_g, g_sum))
            b.solved_air_rise = float(blend(b.solved_air_rise, rise))
        vol_mm3 = np.einsum("i,j,k->ijk", np.diff(grid.xf), np.diff(grid.yf), np.diff(grid.zf))
        for k, des in sink_of.items():
            sn = fem_sinks.get(des)
            if sn is None:
                continue
            if k in conducting:
                # The base's temperature over the part, from the grid; its
                # conductance to the room's air: the heat over that rise.
                _d, contact, _v = conducting[k]
                wv = vol_mm3[contact]
                t_base = float((air_res.T[contact] * wv).sum() / wv.sum())
                q_in = float((case.q[contact] * wv * 1e-9).sum())
                if t_base - ambient_c > 0.05 and q_in > 0:
                    sn.solved_g = float(blend(sn.solved_g, q_in / (t_base - ambient_c)))
                    sn.solved_air_rise = 0.0
                    sn.solved_conducting = True
                continue
            sel = so == k
            g_sum = float(patches.k[sel].sum())
            rise = (float((patches.k[sel] * t_air[sel]).sum()) / g_sum - ambient_c
                    if g_sum > 0 else 0.0)
            sn.solved_g = float(blend(sn.solved_g, g_sum))
            sn.solved_air_rise = float(blend(sn.solved_air_rise, rise))
        # 5. The board model again.
        new = model.solve(ambient_c, tol_k=tol_k, t_surround_c=t_surround_c)
        change = float(np.max(np.abs(new.t_nodes - result.t_nodes)))
        if new.bodies_c:
            change = max(change, max(abs(v - result.bodies_c.get(d, v))
                                     for d, v in new.bodies_c.items()))
        for d, sr in new.sinks.items():
            old = result.sinks.get(d)
            if old is not None:
                change = max(change, abs(sr.t_c - old.t_c))
        result = new
        history.append(change)
        say(f"exchange {exchanges}: largest change {change:.3g} K ({air_res.iterations} air "
            f"iterations, mass {air_res.history[-1][0]:.1e})")
        if on_step is not None:
            on_step(exchanges, change)
        if check is not None:
            check()
        # Settled: the board stopped moving and the air converged in this
        # stretch (it stopped before its iterations ran out).
        if change < couple_tol_k and air_res.converged:
            break
    assert air_res is not None
    # The views read each face's local air from the result (as a warming
    # stream's): the solved air beside each node, where it touches air.
    for name, face in (("top", model.top), ("bottom", model.bottom)):
        if face.solved_air_rise is not None:
            result.air_c[name] = ambient_c + np.asarray(face.solved_air_rise, dtype=np.float64)
    _room_coefficients(model, result, ambient_c)
    sol = AirSolution(grid, region, case, air_res, exchanges, history, air_its,
                      time.perf_counter() - t0)
    if not (air_res.converged and history and history[-1] < couple_tol_k):
        log.warning("The solved air had not settled after %d air iterations (last change "
                    "%.3g K).", air_its, history[-1] if history else float("nan"))
    return result, sol
