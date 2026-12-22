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

import hashlib
import logging
import time
from collections import deque
from collections.abc import Callable, Mapping
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import dataclass, field

import numpy as np

from fyta.cfd import fv3d, mesh
from fyta.cfd.fv2d import Fluid
from fyta.cfd.geometry import board_solids
from fyta.cfd.quality import (
    AIR_QUALITIES,
    DRAFT_GUIDANCE,
    MISSING_BOARD,
    STANDARD,
    SettlingRange,
    quality_for,
    settling_note,
)
from fyta.cfd.region import (
    INSULATED,
    NEXT_BOARD,
    WALL,
    AirRegion,
    envelope_of,
    gravity,
    region_for,
)

log = logging.getLogger(__name__)

#: A solid held at a temperature in the air solve conducts this well
#: (W/m K), so its cells' temperature is its surface's.
K_HELD = 1.0e4
#: The coupling stops when no surface moves by more than this (K) between
#: two exchanges and the air has converged; else after this many air
#: iterations in all.
COUPLE_TOL_K = STANDARD.couple_tol_k
AIR_ITER_MAX = 3000
#: Air iterations between two exchanges: the air and the board converge
#: together, neither waiting for the other. How many exchanges a run needs
#: is set by the coupling (the relaxation), hardly by the air's iterations
#: between them: 25 settled in the exchanges 50 did, for half the air work.
EXCHANGE_EVERY = STANDARD.every
#: Each exchanged value moves this share of the way to its new value (damps
#: the coupling's swing): 0.7 settled the fixture board in 22 exchanges
#: where 0.5 took 26, to the same answer.
EXCHANGE_RELAX = STANDARD.relax
#: The board has settled (:func:`settled`) when, over two windows of this
#: many exchanges, the mean of each watched temperature moved less than
#: SETTLE_SHARE of its rise over the room, or SETTLE_FLOOR_K if more. A hot
#: board's plume wanders, so its exchanges never all fall under a fixed
#: change; their means settle. On the fixture board at 0.5 mm this stops in
#: half the 3000 iterations, within 0.8 K of where 3000 got to.
SETTLE_WINDOW = 5
SETTLE_SHARE = STANDARD.settle_share
SETTLE_FLOOR_K = STANDARD.settle_floor_k
#: ... and each window at least this many air iterations (so shorter
#: exchanges don't make the test looser in the air's own time: a fine
#: grid's board creeps slowly).
SETTLE_ITERS = STANDARD.settle_iters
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
    #: What kind of flow it is (:func:`flow_key`): a later run starts from
    #: this air only when its own is the same kind.
    flow: tuple = ()
    #: Each conducting heatsink's conductance to the room's air (W/K), by
    #: designator: a run started from this air starts its sinks from it.
    sink_g: dict[str, float] = field(default_factory=dict)
    #: Why it stopped: "settled", "converged" or "limit" (its iterations
    #: ran out).
    stopped: str = "limit"
    #: Nested grids (:mod:`fyta.cfd.nest`): :attr:`grid` is then the fine
    #: grid round the board, these the coarse grid over the region and its
    #: answer. None: one grid.
    nested: mesh.Nested | None = None
    outer_case: fv3d.Case3D | None = None
    outer_result: fv3d.Result3D | None = None
    quality: str = "standard"
    #: Device that finished the solve. Old cached results did not record it.
    device: str | None = None
    #: Interpolation maps for a rerun, keyed by both the source and the target.
    _weights: _Weights | None = field(default=None, repr=False, compare=False)
    #: Zero means the cell centres missed the board. Unknown on older runs.
    board_cells: int | None = None
    #: When two means agree a wake can still move from one part to the next.
    settling: SettlingRange | None = None
    #: A record of every exchange, for studying where a run should stop:
    #: the names of :func:`readings`, then one row per exchange of
    #: ``(seconds from the start, air iterations so far, whether the air
    #: converged in its stretch, the readings)``.
    reading_names: list[str] = field(default_factory=list)
    trace: list[tuple[float, int, bool, np.ndarray]] = field(default_factory=list)
    #: The board is solved against the mean air of this many exchanges,
    #: because its temperatures never stopped wandering. 0: against the last.
    averaged: int = 0

    @property
    def t_air_c(self) -> np.ndarray:
        return self.result.T

    @property
    def n_cells(self) -> int:
        nested = getattr(self, "nested", None)
        return nested.n_cells if nested is not None else self.grid.n_cells

    def describe(self) -> str:
        g = self.grid
        air = self.result.T[g.owner < 0]
        nested = getattr(self, "nested", None)
        how = (f"{self.n_cells:,} cells: a fine grid of {g.n_cells:,} round the board in a "
               f"coarse one over the region" if nested is not None
               else f"{g.n_cells:,} cells ({g.n_air:,} air)")
        where = f" on {self.device.upper()}" if self.device else ""
        warning = " " + MISSING_BOARD if self.board_cells == 0 else ""
        if self.quality == "draft":
            warning += " " + DRAFT_GUIDANCE
        recent = " " + settling_note(self.settling) if self.settling else ""
        if averaged := getattr(self, "averaged", 0):
            recent = (f" The board's temperatures wander, so it is solved against the mean air "
                      f"of the last {averaged} exchanges.{recent}")
        return (f"Solved air, {AIR_QUALITIES[self.quality].label}{where} with {how}, {self.exchanges} "
                f"exchanges with the board model ({self.air_iterations} air iterations, "
                f"{self.seconds:.0f} s, {_STOPPED.get(self.stopped, self.stopped)}). Air "
                f"{float(air.min()):.1f} - {float(air.max()):.1f} C.{warning}{recent}")

    def slice_cells(self, z_mm: float) -> list[tuple[np.ndarray, np.ndarray, np.ndarray,
                                                     np.ndarray]]:
        """The air's temperature on the level plane at *z_mm*: per grid,
        ``(xf, yf, T (nx, ny), keep (nx, ny))``, keep the air cells to draw
        (the coarse grid's where the fine one does not reach)."""
        out = []
        g = self.grid
        k = int(np.clip(np.searchsorted(g.zf, z_mm) - 1, 0, len(g.zf) - 2))
        in_box = g.zf[0] <= z_mm <= g.zf[-1]
        if in_box:
            out.append((g.xf, g.yf, self.result.T[:, :, k], g.owner[:, :, k] < 0))
        nested = getattr(self, "nested", None)
        res = getattr(self, "outer_result", None)
        if nested is not None and res is not None:
            o = nested.outer
            ko = int(np.clip(np.searchsorted(o.zf, z_mm) - 1, 0, len(o.zf) - 2))
            keep = np.ones(o.shape[:2], bool)
            if in_box:
                (i0, i1), (j0, j1), _ = nested.box
                keep[i0:i1, j0:j1] = False
            out.append((o.xf, o.yf, res.T[:, :, ko], keep))
        return out

    def velocity_at(self, pts_mm: np.ndarray) -> np.ndarray:
        """The air's velocity (m/s, ``(n, 3)``) at points *pts_mm* (``(n,
        3)``, the board's frame): the centre value of the cell holding each,
        from the fine grid where it reaches, else the coarse one; NaN in
        solids and outside the region."""
        pts = np.asarray(pts_mm, float).reshape(-1, 3)
        out = np.full((len(pts), 3), np.nan)
        todo = np.ones(len(pts), bool)
        grids = [(self.grid, self.result)]
        nested = getattr(self, "nested", None)
        res = getattr(self, "outer_result", None)
        if nested is not None and res is not None:
            grids.append((nested.outer, res))
        for g, r in grids:
            idx = []
            inside = todo.copy()
            for a, f in enumerate((g.xf, g.yf, g.zf)):
                f = np.asarray(f)
                inside &= (pts[:, a] >= f[0]) & (pts[:, a] <= f[-1])
                idx.append(np.clip(np.searchsorted(f, pts[:, a]) - 1, 0, len(f) - 2))
            if not inside.any():
                continue
            i, j, k = (x[inside] for x in idx)
            air = g.owner[i, j, k] < 0
            vc = np.stack([0.5 * (r.u[i, j, k] + r.u[i + 1, j, k]),
                           0.5 * (r.v[i, j, k] + r.v[i, j + 1, k]),
                           0.5 * (r.w[i, j, k] + r.w[i, j, k + 1])], axis=1)
            vc[~air] = np.nan
            out[inside] = vc
            todo &= ~inside
        return out


_STOPPED = {"settled": "the board settled", "converged": "converged",
            "limit": "stopped at the iteration limit before the board settled"}


def watched(result) -> np.ndarray:
    """The temperatures (C) whose settling ends a run: the board's hottest
    node, each part's junction, each heatsink."""
    vals = [float(result.t_nodes.max())]
    vals += [float(result.parts[d].t_junction_c) for d in sorted(result.parts)]
    vals += [float(result.sinks[d].t_c) for d in sorted(result.sinks)]
    return np.asarray(vals)


def reading_names(result, layers: int) -> list[str]:
    """The names of :func:`readings`, in its order."""
    names = ["peak", *(f"layer {i}" for i in range(layers))]
    for d in sorted(result.parts):
        part = result.parts[d]
        names += [f"{d} junction", f"{d} board"]
        if part.t_case_c is not None:
            names.append(f"{d} case")
    return names + [f"heatsink {d}" for d in sorted(result.sinks)]


def readings(result) -> np.ndarray:
    """The temperatures (C) a report shows, at one exchange: the board's
    hottest node, each layer's, each part's junction, board and case, each
    heatsink. Wider than :func:`watched`, which decides the stop."""
    vals = [float(result.t_nodes.max()), *result.t_nodes.max(axis=1).tolist()]
    for d in sorted(result.parts):
        part = result.parts[d]
        vals += [float(part.t_junction_c), float(part.t_board_c)]
        if part.t_case_c is not None:
            vals.append(float(part.t_case_c))
    vals += [float(result.sinks[d].t_c) for d in sorted(result.sinks)]
    return np.asarray(vals)


def _settling_range(result, track: list[np.ndarray], window: int) -> SettlingRange | None:
    """Summarise the same readings as watched(), preserving their order."""
    if len(track) < 2 * window:
        return None
    labels = ["the board peak", *(f"{d} junction" for d in sorted(result.parts)),
              *(f"heatsink {d}" for d in sorted(result.sinks))]
    if any(len(t) != len(labels) for t in track[-2 * window:]):
        return None
    recent = np.asarray(track[-window:])
    i = int(np.argmax(np.ptp(recent, axis=0)))
    values = recent[:, i]
    low, high = float(values.min()), float(values.max())
    before = np.asarray(track[-2 * window:-window])[:, i]
    return SettlingRange(at=labels[i], window=window, minimum_c=low, maximum_c=high,
                         range_k=high - low, mean_change_k=float(abs(values.mean() - before.mean())))


def settled(track: list[np.ndarray], ambient_c: float, window: int = SETTLE_WINDOW,
            share: float = SETTLE_SHARE, floor_k: float = SETTLE_FLOOR_K) -> bool:
    """Whether the watched temperatures (:func:`watched`, one row per
    exchange) have settled: the mean of the last *window* exchanges within
    *share* of each one's rise (or *floor_k*) of the mean of the *window*
    before."""
    if len(track) < 2 * window or len({len(t) for t in track[-2 * window:]}) != 1:
        return False
    last = np.mean(track[-window:], axis=0)
    before = np.mean(track[-2 * window:-window], axis=0)
    tol = np.maximum(floor_k, share * np.abs(last - ambient_c))
    return bool(np.all(np.abs(last - before) < tol))


#: The windows of exchanges tried for a mean, shortest first. A wake can
#: sit on a level for a dozen exchanges and then leave it, so no shorter
#: window can be trusted.
MEAN_WINDOWS = (16, 24, 32, 48)
#: A reading whose steps go the same way this often is drifting, not
#: wandering, and its mean lags behind it.
ONE_WAY_SHARE = 0.8
#: The ratio assumed for a slow fall hidden under a plume's wander, until
#: the run has shown its own.
SLOW_RATIO = 0.9
#: The exchanges a wandering reading is judged on (:func:`remaining_change`).
WANDER_JUDGED = 12
#: Changes under this (K) say nothing of how a run falls: late on, the air
#: beside a few cells creeps by nearly equal small steps. A slow mode that
#: matters has shown its ratio while its changes were larger.
RATIO_FLOOR_K = 0.01
#: A wake's readings drift for a dozen exchanges at a time. Once a run is
#: seen to wander, this many times the air iterations pass between two
#: exchanges, so a mean over as many board solves covers more of the wake.
WANDER_STRETCH = 3


def room_for_mean(left: int, every: int) -> bool:
    """Whether *left* air iterations hold the shortest mean of a wake, at
    :data:`WANDER_STRETCH` times *every* between exchanges. Without that
    room the longer stretches buy no mean. They only leave the board fewer
    exchanges before the limit, and so further behind its air."""
    return left >= MEAN_WINDOWS[0] * WANDER_STRETCH * every


def slowest_seen(history) -> float:
    """The slowest ratio by which the largest change per exchange has been
    seen to fall, over any three exchanges in a row that all fell. 0: none.
    A run goes on falling at least this slowly: its quick modes die first."""
    c = np.asarray(history, float)
    slow = 0.0
    for e in range(3, len(c)):
        four = c[e - 3:e + 1]
        if four[-1] >= RATIO_FLOOR_K and np.all(np.diff(four) < 0):
            slow = max(slow, float((four[-1] / four[0]) ** (1.0 / 3.0)))
    return min(slow, 0.999)


def slowest_ratio(history) -> float:
    """:func:`slowest_seen`, and at least :data:`SLOW_RATIO`: for a fall
    hidden under a wander, where a slower mode can outlast the one seen."""
    return max(SLOW_RATIO, slowest_seen(history))


def _left_over(drift: np.ndarray, ratio: float, exchanges: int) -> np.ndarray:
    """What a fall by *ratio* per exchange still has to give, when the mean
    of *exchanges* of them differs by *drift* from the mean of as many
    before. Never less than the drift itself."""
    block = ratio ** exchanges
    return drift * max(1.0, block / (1.0 - block))


def remaining_change(track, ratio: float = SLOW_RATIO, least: int = 8,
                     slow: float = 0.0) -> np.ndarray:
    """How far each watched temperature may still be from where it is
    heading (K), from its last twelve exchanges at most.

    Every step the same way: a fall. With a ratio r between a step and the
    one before, the steps still to come add up to the last one times
    r / (1 - r). The ratio is taken from the last two steps over the two
    before, which a little noise does not upset. Steps that are not
    shrinking are taken to fall by *ratio* from here on: small ones are
    rounding, large ones fail any allowance.

    A reversal among them: the reading is wandering. The last may be
    twice the standard deviation of the last eight readings from their
    mean. Fewer, or their range, can look quiet by chance in a wake that
    ranges much further. A plume can also leave its level for a dozen
    exchanges and come back, quiet all the while, so a wander is judged on
    twelve exchanges: the drift between their two halves is taken as a
    fall by *ratio* (:func:`slowest_ratio`), and what that fall has left is
    counted too.

    *least*: the fewest exchanges to judge a fall on. A wake's jitter can
    stay hidden under the first few steps of a fall, so the default is the
    eight a wander needs. Five do where the run is known to be steady.
    *slow*: a ratio the run is known to fall by however fast its last steps
    shrank (:attr:`Trend.slow`): the air catching up after an extrapolation
    settles quickly and hides the slow fall under it."""
    long = np.asarray(track[-WANDER_JUDGED:], float)
    x = long[-8:]
    if len(x) < max(5, least):
        return np.full(x.shape[1:], np.inf)
    step = np.diff(x[-5:], axis=0)
    size = np.abs(step)
    still = np.all(step == 0, axis=0)
    # Five readings of a wake are in order one time in sixty. Eight are not.
    every = np.diff(x, axis=0)
    one_way = (np.all(every >= 0, axis=0) | np.all(every <= 0, axis=0)) & ~still
    early, late = size[:2].sum(axis=0), size[2:].sum(axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.sqrt(late / early)
        tail = late * r * r / ((1.0 + r) * (1.0 - r))
    if slow > 0:
        tail = np.maximum(tail, size[-1] * slow / (1.0 - slow))
        ratio = max(ratio, slow)
    falling = one_way & (late < early)
    level = 0.5 * late * ratio / (1.0 - ratio)
    wander = 2.0 * x.std(axis=0, ddof=1)
    if len(long) == WANDER_JUDGED:
        half = WANDER_JUDGED // 2
        drift = np.abs(long[half:].mean(axis=0) - long[:half].mean(axis=0))
        wander = np.maximum(wander, _left_over(drift, ratio, half))
    else:
        wander = np.where(wander > 0, np.inf, 0.0)
    return np.where(still, 0.0, np.where(falling, tail, np.where(one_way, level, wander)))


def wandering(track, ambient_c: float, share: float, floor_k: float) -> bool:
    """Whether a watched temperature has turned back three times within
    the last eight exchanges and its standard deviation about its own
    trend is more than its allowance: a wake that no single exchange can
    stand for. A fall that turns back once is not one, however far it
    falls, and a plume that wanders by less settles on a single exchange
    sooner than on a mean."""
    x = np.asarray(track[-8:], float)
    if len(x) < 8 or x.ndim != 2:
        return False
    step = np.diff(x, axis=0)
    turns = (step[1:] * step[:-1] < 0).sum(axis=0)
    at = np.arange(len(x)) - 0.5 * (len(x) - 1)
    slope = (at @ (x - x.mean(axis=0))) / float(at @ at)
    scatter = (x - x.mean(axis=0) - np.outer(at, slope)).std(axis=0, ddof=2)
    allowed = np.maximum(floor_k, share * np.abs(x[-1] - ambient_c))
    return bool(np.any((turns >= 3) & (scatter > allowed)))


def mean_doubt(rows, ratio: float = SLOW_RATIO) -> np.ndarray:
    """How far the mean of each column of *rows* (exchanges) may be from
    the mean of many more (K): the larger of what the drift between its two
    halves says is left of a fall by *ratio*, and twice its standard error.
    The error is the larger of two estimates: from four batches, because
    neighbouring exchanges are not independent, and from every exchange,
    because four batches can agree by chance. Infinite where the column is
    drifting one way (:data:`ONE_WAY_SHARE`)."""
    x = np.asarray(rows, float)
    half = len(x) // 2
    drift = np.abs(x[half:].mean(axis=0) - x[:half].mean(axis=0))
    batches = np.array([b.mean(axis=0) for b in np.array_split(x, 4)])
    error = np.maximum(batches.std(axis=0, ddof=1) / 2.0,
                       x.std(axis=0, ddof=1) / np.sqrt(len(x)))
    doubt = np.maximum(_left_over(drift, ratio, half), 2.0 * error)
    step = np.diff(x, axis=0)
    up, down = (step > 0).sum(axis=0), (step < 0).sum(axis=0)
    one_way = np.maximum(up, down) > ONE_WAY_SHARE * np.maximum(up + down, 1)
    return np.where(one_way & (up + down > 0), np.inf, doubt)


def stop_test(track, history, ambient_c: float, share: float, floor_k: float, *,
              least: int = 8, slow: float = 0.0, means: bool = True) -> int | None:
    """Whether a run may stop on what remains, and what it then reports.

    0: every watched temperature is within its allowance (*share* of its
    rise, or *floor_k*) of where it is heading; report the last board.
    A window of :data:`MEAN_WINDOWS`: the temperatures wander by more than
    that, and the mean over that many exchanges is known to within the
    allowance; report the board against the mean air of those exchanges.
    None: go on. *history*: the largest change at every exchange so far.
    *least*, *slow*: see :func:`remaining_change`. *means*: whether the run
    has been judged a wake (:func:`wandering`). A plume that leaves its
    level once and comes back is no wake, and a mean taken across its
    excursion is no answer, so only a wake may stop on a mean."""
    if len(track) < 5 or len({len(t) for t in track[-WANDER_JUDGED:]}) != 1:
        return None
    last = np.asarray(track[-1], float)
    allowed = np.maximum(floor_k, share * np.abs(last - ambient_c))
    ratio = slowest_ratio(history)
    slow = max(slow, slowest_seen(history))
    if np.all(remaining_change(track, ratio, least, slow) <= allowed):
        return 0
    if not means:
        return None
    for n in MEAN_WINDOWS:
        if len(track) < n:
            break
        rows = track[-n:]
        if len({len(t) for t in rows}) == 1 and np.all(mean_doubt(rows, ratio) <= allowed):
            return n
    return None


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


def air_device(settings) -> str:
    """Where solved air's linear solves run: "gpu" when the settings say
    so (or "auto") and an NVIDIA card with CuPy is there, else "cpu"."""
    want = str(getattr(settings, "air_device", "auto"))
    if want == "cpu":
        return "cpu"
    from fyta.cfd import gpu, warmup
    warmup.wait_for_gpu(settings)
    return "gpu" if gpu.available() else "cpu"


def flow_key(region: AirRegion, settings) -> tuple:
    """The kind of flow a run solves: gravity's direction, the inlet and
    outlet sides (none in still air) and the turbulence model. A run starts
    from an earlier one's air only when they match: the flow in the other
    direction is a worse start than none."""
    inlet, outlet = forced_faces(region, settings)
    g = tuple(round(float(c), 6) for c in gravity(settings.orientation))
    flow = (g, inlet, outlet, str(getattr(settings, "air_turbulence", "laminar")))
    # Keep old Standard runs usable. A preview must not seed a higher
    # accuracy result, even if the two modes happen to share a grid.
    quality = quality_for(settings)
    return flow if quality == STANDARD else (*flow, quality.name)


def start_from(prev: AirSolution | None, case: fv3d.Case3D, flow: tuple,
               ambient_c: float, outer: bool = False) -> fv3d.Result3D | None:
    """The air to start a run from: *prev*'s (the last run's), when it is the
    same kind of flow (:func:`flow_key`). On the same grid it is taken as it
    is (the run goes on from where the last stopped); on another (a part
    moved, the region resized, a finer grid) its velocities, pressure and
    temperature are interpolated onto *case*'s, each on its own staggered
    positions, nearest inside where the new grid reaches past the old.
    Temperatures are taken as rises over the ambient, so a warmer room
    starts from the same rises. *outer*: *case* is a coarse grid over the
    region (nested grids): from *prev*'s coarse grid if it had one, else its
    only grid. None: start from rest."""
    if prev is None or getattr(prev, "flow", ()) != flow or flow == ():
        return None
    old, pc = prev.result, prev.case
    if outer and getattr(prev, "outer_result", None) is not None:
        old, pc = prev.outer_result, prev.outer_case
    if old is None or pc is None or not all(np.isfinite(a).all()
                                            for a in (old.u, old.v, old.w, old.p, old.T)):
        return None
    shift = ambient_c - float(pc.fluid.t_ref)
    same = (old.T.shape == case.shape
            and all(len(a) == len(b) and np.allclose(a, b, rtol=0, atol=1e-9)
                    for a, b in ((pc.xf, case.xf), (pc.yf, case.yf), (pc.zf, case.zf))))
    if same:
        return fv3d.Result3D(case, old.u.copy(), old.v.copy(), old.w.copy(), old.p.copy(),
                             old.T + shift, 0, False, 0.0, [], mu_t=None)
    from fyta.cfd._interpolation import axis_terms, resample
    of = (pc.xf, pc.yf, pc.zf)
    nf = (case.xf, case.yf, case.zf)
    faces = [axis_terms(a, b, extrapolate=False) for a, b in zip(of, nf, strict=True)]
    centres = [axis_terms(a, b, extrapolate=False)
               for a, b in zip(pc.centres(), case.centres(), strict=True)]

    def onto(arr: np.ndarray, stag: int | None) -> np.ndarray:
        if arr.shape != tuple(n + (a == stag) for a, n in enumerate(pc.shape)):
            raise ValueError("Air field does not match its grid")
        axes = [faces[a] if a == stag else centres[a] for a in range(3)]
        return resample(arr, axes)

    return fv3d.Result3D(case, onto(old.u, 0), onto(old.v, 1), onto(old.w, 2),
                         onto(old.p, None), onto(old.T, None) + shift, 0, False, 0.0, [],
                         mu_t=None)


@dataclass
class _Weights:
    """The small interpolation maps, never a Delaunay triangulation."""
    key: bytes
    top: NodeWeights
    bottom: NodeWeights
    image: NodeWeights | None


def _map_key(*arrays: np.ndarray) -> bytes:
    # Values must be at precisely the same nodes, in precisely the same
    # order. A change of board, part position or grid can change any one.
    key = hashlib.sha256()
    for a in arrays:
        key.update(str((a.shape, a.dtype.str)).encode())
        key.update(np.ascontiguousarray(a).view(np.uint8))
    return key.digest()


def _triangulate_nodes(xy):
    """Both faces (and the next board in a stack) have the same nodes."""
    from scipy.spatial import Delaunay
    tri = Delaunay(xy)
    # SciPy builds these lazily. Do it alongside the initial board solve.
    _ = tri.transform
    return tri


class NodeWeights:
    """The board model's nodal values at fixed points, worked out once: each
    point's triangle of the nodes' triangulation and its weights there
    (linear, as scipy's LinearNDInterpolator), the nearest node outside the
    hull. Applying it is a weighted sum, so a run's exchanges (the same
    nodes, the same points, new values each time) do not triangulate again.

    Draft can use the existing finite elements. The diagonals of the
    elements need not match those chosen by the ordinary triangulation.
    A hole can also put a sample outside the board mesh."""

    def __init__(self, xy: np.ndarray, px: np.ndarray, py: np.ndarray, *, tri=None,
                 elements: np.ndarray | None = None) -> None:
        from scipy.spatial import KDTree
        pts = np.column_stack([np.asarray(px, float), np.asarray(py, float)])
        n = len(pts)
        self.idx = np.zeros((n, 3), np.int64)
        self.w = np.zeros((n, 3))
        if not n:
            return
        if elements is not None:
            assert tri is not None
            s, bary = tri.locate_many(px, py)
            inside = s >= 0
            self.idx[inside] = elements[s[inside]]
            self.w[inside] = bary[inside]
        else:
            if tri is None:
                tri = _triangulate_nodes(xy)
            s = tri.find_simplex(pts)
            inside = s >= 0
            if inside.any():
                t = tri.transform[s[inside]]
                b = np.einsum("nij,nj->ni", t[:, :2], pts[inside] - t[:, 2])
                self.idx[inside] = tri.simplices[s[inside]]
                self.w[inside] = np.column_stack([b, 1.0 - b.sum(axis=1)])
        if (~inside).any():
            _d, near = KDTree(xy).query(pts[~inside])
            self.idx[~inside] = np.asarray(near, np.int64)[:, None]
            self.w[~inside, 0] = 1.0

    def __call__(self, values: np.ndarray) -> np.ndarray:
        return (np.asarray(values)[self.idx] * self.w).sum(axis=1)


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
    #: K with the air's conductivity at the reference temperature (the air
    #: solve's when its properties are fixed; :attr:`k` is scaled from it
    #: when they follow the temperature).
    k_fixed: np.ndarray = field(default_factory=lambda: np.zeros(0))

    def __post_init__(self) -> None:
        if len(self.k_fixed) != len(self.k):
            self.k_fixed = self.k.copy()


class _FaceColumns:
    """Sum patches and relax the boundary once per column of air.

    All the nodes in a column get the same values unless the caller
    supplied its own starting boundary. In that case relax per node.
    """

    def __init__(self, face, nodes, shape, patches, mask):
        self.face = face
        self.nodes = nodes
        self.by_node = face.solved_h is not None or face.solved_air_rise is not None
        self.h = self.rise = None
        #: The last exchange's own values by column, before any relaxation.
        self.raw: tuple[np.ndarray, np.ndarray] | None = None
        self.at = np.flatnonzero(mask)
        cells = patches.solid[self.at]
        self.columns = cells[:, 0] * shape[1] + cells[:, 1]
        self.count = shape[0] * shape[1]
        self.area = self._sum(patches.area[self.at])

    def _sum(self, values):
        total = np.zeros(self.count)
        np.add.at(total, self.columns, values)
        return total

    def update(self, conductance, temperature, ambient, blend):
        k = conductance[self.at]
        kk = self._sum(k)
        ka = self._sum(k * temperature[self.at])
        h = np.where(self.area > 0, kk / np.maximum(self.area, 1e-30), 0.0)
        air = np.where(kk > 0, ka / np.maximum(kk, 1e-30), ambient)
        self.apply(h, air - ambient, blend)

    def state(self) -> tuple[np.ndarray, np.ndarray]:
        """The relaxed coefficient and air rise the board model has now."""
        h, rise = ((self.face.solved_h, self.face.solved_air_rise) if self.by_node
                   else (self.h, self.rise))
        if h is None or rise is None:
            raise ValueError("No exchange has set this face yet")
        return h, rise

    def restore(self, h, rise) -> None:
        """Set values in the form :meth:`state` gives them."""
        if self.by_node:
            self.face.solved_h, self.face.solved_air_rise = h, rise
        else:
            self.put(h, rise)

    def put(self, h, rise) -> None:
        """Set values by column, with no relaxation."""
        self.h, self.rise = h, rise
        self.face.solved_h = h[self.nodes]
        self.face.solved_air_rise = rise[self.nodes]

    def apply(self, h, rise, blend):
        self.raw = (h, rise)
        face, nodes = self.face, self.nodes
        if self.by_node:
            face.solved_h = blend(face.solved_h, h[nodes])
            face.solved_air_rise = blend(face.solved_air_rise, rise[nodes])
        else:
            self.h = blend(self.h, h)
            self.rise = blend(self.rise, rise)
            face.solved_h = self.h[nodes]
            face.solved_air_rise = self.rise[nodes]


class Trend:
    """Follow a steady trend in the air beside the board ahead of the exchanges.

    Where one slow mode is left, each exchange moves the air temperatures
    the board is given by the last move times a ratio r, and the moves still
    to come add up to r / (1 - r) of the last. Add that at once (Aitken's
    extrapolation). The ratio is the projection of the last move on the one
    before, and nothing is added unless the two point the same way, so a
    wandering plume or a wake is left alone. After an extrapolation the air
    has to catch up, so the next two moves are not used.
    """

    #: Exchanges between two extrapolations.
    GAP = 3
    #: The two moves' directions must agree this well (their cosine).
    ALIGNED = 0.99
    #: The most moves added at once, and the most kelvin. The moves wanted
    #: grow without limit as the ratio nears one, and so does their error.
    MOVES = 40.0
    JUMP_K = 24.0
    #: A move under this share of the run's largest cannot show a slower
    #: ratio than the larger moves did. Late in a run the air beside a few
    #: cells creeps at nearly the same small step, which is no slow mode.
    CLEAR_SHARE = 0.05

    def __init__(self, worth_k: float) -> None:
        #: Below this many kelvin an extrapolation is not worth the
        #: exchanges the stopping test then needs to see the board settle.
        self.worth_k = worth_k
        #: The slowest ratio an extrapolation has used on moves large
        #: enough to show it (:attr:`CLEAR_SHARE`). The run still falls by
        #: it under the quicker steps of the air catching up after an
        #: extrapolation. 0: none yet.
        self.slow = 0.0
        self._largest = 0.0
        self._state: list[np.ndarray] | None = None
        self._move: np.ndarray | None = None
        self._last = 0
        self.off = False

    @staticmethod
    def _rise(state: list[np.ndarray]) -> np.ndarray:
        return np.concatenate([state[1].ravel(), state[3].ravel()])

    def next(self, exchange: int, state: list[np.ndarray]) -> list[np.ndarray] | None:
        """The boundary to use in place of *state* (both faces' coefficient
        and air rise, then the bodies' and sinks' own), or None to keep it."""
        before, self._state = self._state, state
        if before is None or any(a.shape != b.shape for a, b in zip(before, state, strict=True)):
            self._move = None
            return None
        move = self._rise(state) - self._rise(before)
        earlier, self._move = self._move, move
        if self.off or earlier is None or not move.size:
            return None
        a, b, c = float(earlier @ earlier), float(move @ move), float(earlier @ move)
        largest = float(np.max(np.abs(move)))
        if (not np.isfinite([a, b, c]).all() or c < self.ALIGNED * (a * b) ** 0.5
                or not 0.3 * a < c < a):
            return None
        self._largest = max(self._largest, largest)
        ratio = c / a
        clear = largest >= self.CLEAR_SHARE * self._largest
        if not clear and self.slow > 0:
            ratio = min(ratio, self.slow)
        wanted = ratio / (1.0 - ratio)
        if exchange - self._last < self.GAP or wanted * largest < self.worth_k:
            return None
        if clear:
            self.slow = max(self.slow, ratio)
        moves = min(wanted, self.MOVES, self.JUMP_K / largest)
        ahead = [new + moves * (new - old) for old, new in zip(before, state, strict=True)]
        # A film coefficient or a conductance cannot go below nothing.
        for i in (0, 2):
            np.maximum(ahead[i], 0.0, out=ahead[i])
        self._state = ahead
        self._last = exchange
        return ahead


def _sink_cells(grid: mesh.Grid3D, case: fv3d.Case3D, owner: int,
                conductivity: float, bottom: bool) -> tuple[np.ndarray, np.ndarray]:
    """Set the sink's conductivity and find its contact cells and volumes in mm³."""
    mask = grid.owner == owner
    case.k[mask] = conductivity
    # The neighbour towards the part must be another solid. The outer
    # plane cannot touch anything beyond the edge of the grid.
    if bottom:
        mask[:, :, -1] = False
        base, other = mask[:, :, :-1], grid.owner[:, :, 1:]
    else:
        mask[:, :, 0] = False
        base, other = mask[:, :, 1:], grid.owner[:, :, :-1]
    base &= other >= 0
    base &= other != owner
    contact = np.flatnonzero(mask)
    i, j, k = np.unravel_index(contact, grid.shape)
    volume = np.einsum("i,i,i->i", np.diff(grid.xf)[i], np.diff(grid.yf)[j], np.diff(grid.zf)[k])
    return contact, volume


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
        elif kind in (INSULATED, NEXT_BOARD):
            # No heat through it (a next board's face over the board is
            # held at the board's back-face temperatures each exchange, by
            # solve_coupled).
            sides.append(fv3d.Side3D.uniform(sh, fv3d.WALL, t=ambient_c, t_fixed=False))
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


def _exchange_change(new, old, kernels=None) -> float:
    """Largest board, body or sink change between two air exchanges."""
    # The compiled board reduction avoids two full temperature arrays.
    # Check the shape first as its inner loop assumes equal lengths.
    if kernels is not None and new.t_nodes.shape == old.t_nodes.shape:
        change = kernels.maximum(new.t_nodes.ravel(), old.t_nodes.ravel())
    else:
        change = float(np.max(np.abs(new.t_nodes - old.t_nodes)))
    for d, v in new.bodies_c.items():
        change = max(change, abs(v - old.bodies_c.get(d, v)))
    for d, sr in new.sinks.items():
        if d in old.sinks:
            change = max(change, abs(sr.t_c - old.sinks[d].t_c))
    return change


def _stable_boundary(model, forced: bool, stack: bool) -> bool:
    """Where a run is steady enough for the shortcuts that change its
    first exchanges: a preconditioner in single precision, a warm start
    with no board solve of its own, and predicted walls between stacked
    boards. Rounding the first exchange differently can move an unsteady
    wake or plume, so forced flows, open flows with several heat loads and
    more complex board boundaries go without them.
    """
    if (forced or model.top.stream is not None or model.bottom.stream is not None
            or model.extras or model.fixed or model.contacts or model.sinks
            or any(f.sun_w_m2 > 0 or f.body_sun_w_m2 > 0 for f in (model.top, model.bottom))
            or (model.node_heat_w is not None and np.any(model.node_heat_w))):
        return False
    return stack or sum(p.power_w > 0 for p in model.parts) == 1


def _board_card_wanted(model, settings) -> bool:
    """Whether the card can take the board's equations as well as the air's."""
    if (getattr(settings, "air_device", "auto") == "cpu" or model.fixed or model.extras
            or model.top.stream is not None or model.bottom.stream is not None):
        return False
    from fyta.thermal.gpu_board import MIN_ROWS
    return model.n_unknowns >= MIN_ROWS


def preparing_board_card(model, settings) -> bool:
    """Skip speculative CPU reordering only when the card has been detected."""
    from fyta.cfd import gpu
    if gpu._cp is None:
        return False
    return _board_card_wanted(model, settings)


def solve_coupled(model, settings, board, outline, bodies: Mapping, *, ambient_c: float,
                  sinks: Mapping | None = None, sink_models: Mapping | None = None,
                  t_surround_c: float | None = None, wall_c: float | None = None,
                  tol_k: float = 1e-3, couple_tol_k: float = COUPLE_TOL_K,
                  air_iter_max: int = AIR_ITER_MAX, every: int = EXCHANGE_EVERY,
                  relax: float = EXCHANGE_RELAX, fine_mm: float | None = None,
                  max_mm: float | None = None, start: AirSolution | None = None,
                  on_step: Callable[[int, float], None] | None = None,
                  detail: Callable[[str], None] | None = None,
                  check: Callable[[], None] | None = None):
    """``(the board model's result, AirSolution)``: *model* solved with the
    air round it solved (module doc). *bodies*: designator -> the parts'
    :class:`fyta.bodies.BodyShape` (the solids the air flows round).
    *start*: the last run's air, to start from (:func:`start_from`)."""
    with ExitStack() as cleanup:
        return _solve_coupled(
            model, settings, board, outline, bodies, ambient_c=ambient_c, sinks=sinks,
            sink_models=sink_models, t_surround_c=t_surround_c, wall_c=wall_c,
            tol_k=tol_k, couple_tol_k=couple_tol_k, air_iter_max=air_iter_max, every=every,
            relax=relax, fine_mm=fine_mm, max_mm=max_mm, start=start, on_step=on_step,
            detail=detail, check=check, cleanup=cleanup)


def _solve_coupled(model, settings, board, outline, bodies, *, ambient_c, sinks, sink_models,
                   t_surround_c, wall_c, tol_k, couple_tol_k, air_iter_max, every, relax,
                   fine_mm, max_mm, start, on_step, detail, check, cleanup: ExitStack):
    t0 = time.perf_counter()
    say = detail or (lambda _s: None)
    quality = quality_for(settings)
    say(f"Solved air quality: {quality.describe(tol_k)}")
    if quality != STANDARD:
        every, relax = quality.every, quality.relax
        couple_tol_k = quality.couple_tol_k
        tol_k *= quality.board_tol_scale
    env = envelope_of(board, outline)
    region = region_for(settings, env)
    inlet, _outlet = forced_faces(region, settings)
    # A stack's top boundary is the back of the next board at every exchange.
    stack = region.face("above") == NEXT_BOARD
    stable = _stable_boundary(model, inlet is not None, stack)
    # Every kind of flow renews the board's factor at the first exchange and
    # may solve the board on the card. A run is judged against its settled
    # answer (studies/solve_times/budget.py), not against the exchange an
    # earlier version happened to stop on.
    workspace = model.exchange_workspace()
    # The air needs temperatures and heatsink power. Complete the surface
    # heat routes and hidden sheets only for the board returned below.
    workspace.defer_reports = True
    use_card = _board_card_wanted(model, settings)
    precision = str(getattr(settings, "air_precision", "double"))
    flow = flow_key(region, settings)
    # Only the preconditioner may use floats. Keep the tighter checks,
    # stacks and interacting wakes on the full double precision path.
    mixed = stable and not stack and precision == "single" and quality.board_tol_scale >= 1
    xy = model.mesh.xy
    fine = fine_mm if fine_mm is not None else float(getattr(settings, "air_fine_mm", 2.0))
    coarse = max_mm if max_mm is not None else float(getattr(settings, "air_max_mm", 8.0))
    fine, coarse = quality.grid(fine, coarse)
    # A completely independent check can still use the interpolation
    # geometry. The hint decides whether to triangulate in parallel. Only
    # the hash of the actual coordinates below permits a cache hit.
    elements = model.mesh.tris if quality.mesh_transfer else None

    def node_triangles():
        if elements is None:
            return _triangulate_nodes(xy)
        from fyta.viewer.mesh_locator import MeshLocator
        return MeshLocator(xy, elements)

    hint = (fine, coarse, quality.resolve_board, stack, getattr(settings, "air_nest", True),
            quality.mesh_transfer)
    cache = model.mesh._cache
    weights = getattr(start, "_weights", None)
    if weights is None and (saved := cache.get("air_weights")) is not None and saved[0] == hint:
        weights = saved[1]
    from fyta.thermal import _board_cache
    kept_board: list[object] = []

    def board_on_card(device=None) -> None:
        """The last run's levels on the identical conduction matrix (an edit
        to a power or a condition), else a solver that builds its own."""
        from fyta.thermal.gpu_board import BoardSolver
        model.conduction_matrix()
        solver = _board_cache.take_same(model, mixed)
        if solver is None:
            solver = BoardSolver(device, mixed=mixed)
        workspace.board_gpu = solver
        cleanup.callback(lambda: None if kept_board else solver.disable())

    if not use_card:
        _board_cache.release()
    result = triangulation = None
    if start is None or not stable:
        # Import the card runtime and triangulate alongside the initial
        # board solve. A stable warm start supplies its own first boundary.
        with ThreadPoolExecutor(max_workers=2, thread_name_prefix="fyta-air") as pool:
            card_choice = pool.submit(air_device, settings)
            future = pool.submit(node_triangles) if weights is None else None
            if use_card:
                board_on_card(card_choice)
            result = model.solve(ambient_c, workspace=workspace, tol_k=tol_k,
                                 t_surround_c=t_surround_c)
            device = card_choice.result()
            if future is not None:
                triangulation = future.result()
                del future
    else:
        device = air_device(settings)
        if use_card and device == "gpu":
            board_on_card()
    lo, hi = region.bounds(env)
    t = env.thickness
    solids = board_solids(outline, t, bodies, sinks)
    walls = tuple(region.face(s) in (WALL, INSULATED, NEXT_BOARD) for s in
                  ("left", "right", "front", "back", "above", "below"))
    # Nested grids save cells; on a graphics card cells are cheap and the
    # turns between the grids (the coarse one on the processor) cost more
    # than they save: one grid there (1 mm on the fixture board: 85 s
    # against 123 s nested).
    if device == "gpu":
        from fyta.cfd import gpu
        card = gpu.device_name()
        where = f"Solving on the graphics card ({card})" if card else "Solving on the graphics card"
    else:
        where = "Solving on the processor"
    say(where)
    log.info(where)
    nested = (mesh.build_nested(lo, hi, solids, fine_mm=fine, max_mm=coarse, walls=walls,
                                resolve_board=quality.resolve_board)
              if bool(getattr(settings, "air_nest", True)) and device == "cpu" and not stack
              else None)
    flow_quality = quality.for_flow(nested=nested is not None, forced=inlet is not None,
                                    stack=stack)
    if flow_quality != quality:
        quality = flow_quality
        every, relax, couple_tol_k = quality.every, quality.relax, quality.couple_tol_k
        if stack:
            say(f"Stacked boards. Checking changes to {couple_tol_k:g} K.")
        else:
            say(f"Forced flow on nested grids. Up to {every} air iterations per board exchange.")
    window = max(quality.min_window, -(-quality.settle_iters // every))
    if nested is not None:
        grid = nested.inner
        o = nested.outer
        say(f"Air grid: a fine box of {grid.shape[0]} x {grid.shape[1]} x {grid.shape[2]} = "
            f"{grid.n_cells:,} cells round the board, in a coarse grid of {o.shape[0]} x "
            f"{o.shape[1]} x {o.shape[2]} over the region; {nested.n_cells:,} cells in all")
    else:
        grid = mesh.build(lo, hi, solids, fine_mm=fine, max_mm=coarse, walls=walls,
                          resolve_board=quality.resolve_board)
        say(f"Air grid: {grid.shape[0]} x {grid.shape[1]} x {grid.shape[2]} = "
            f"{grid.n_cells:,} cells, {grid.n_air:,} of them air")
    case = build_air_case(grid, region, settings, ambient_c=ambient_c, wall_c=wall_c)
    case.zone = np.where(grid.owner >= 0, grid.owner, -1).astype(np.int64)
    nest = None
    if nested is not None:
        from fyta.cfd.nest import Nest
        nest = Nest(nested, case, build_air_case(nested.outer, region, settings,
                                                 ambient_c=ambient_c, wall_c=wall_c))
    # Conducting heatsinks (a generated or STEP sink; a rated one stays a
    # node): their cells conduct at the sink's own k, the heat coming in
    # through the base cells that sit on the part.
    from fyta.heatsinks import KIND_RATED
    conducting: dict[int, tuple[np.ndarray, np.ndarray, float]] = {}
    for k_s, n in enumerate(s.name for s in grid.solids):
        if not n.startswith("sink:"):
            continue
        des = n.split(":", 1)[1]
        hs = (sink_models or {}).get(des)
        if hs is None or hs.kind == KIND_RATED:
            continue
        sp = (sinks or {}).get(des)
        contact, volumes = _sink_cells(grid, case, k_s, hs.k(), sp is not None and sp.bottom)
        v_contact = float(volumes.sum()) * 1e-9          # m^3
        if v_contact > 0:
            conducting[k_s] = (contact, volumes, v_contact)
    patches = _patches(case)
    xc, yc, zc = (0.5 * (f[1:] + f[:-1]) for f in (grid.xf, grid.yf, grid.zf))
    names = [s.name for s in grid.solids]
    owner = grid.owner
    board_k = names.index("board") if "board" in names else -1
    # The board's cells: their face (top half -> top face) and plan position.
    board_cells = np.argwhere(owner == board_k) if board_k >= 0 else np.zeros((0, 3), int)
    if not len(board_cells):
        log.warning(MISSING_BOARD)
        say(MISSING_BOARD)
    on_top = zc[board_cells[:, 2]] > -0.5 * t
    body_of = {k: n.split(":", 1)[1] for k, n in enumerate(names) if n.startswith("body:")}
    sink_of = {k: n.split(":", 1)[1] for k, n in enumerate(names) if n.startswith("sink:")}
    fem_bodies = {b.designator: b for b in model.bodies}
    fem_sinks = {s.designator: s for s in model.sinks}
    n_layers = model.n_layers
    # Each board-model node's column in the grid.
    ci = np.clip(np.searchsorted(grid.xf, xy[:, 0]) - 1, 0, grid.shape[0] - 1)
    cj = np.clip(np.searchsorted(grid.yf, xy[:, 1]) - 1, 0, grid.shape[1] - 1)
    # The board's top and bottom patches by column: those whose solid cell
    # is the board's and whose air is straight above (top) or below.
    pb = owner[tuple(patches.solid.T)] == board_k
    top_p = pb & (patches.axis == 2) & patches.up
    bot_p = pb & (patches.axis == 2) & ~patches.up
    node_columns = ci * grid.shape[1] + cj
    top = _FaceColumns(model.top, node_columns, grid.shape, patches, top_p)
    bottom = _FaceColumns(model.bottom, node_columns, grid.shape, patches, bot_p)
    # The board columns and the next board's footprint are fixed, including
    # when a warm start gives its air back before the first exchange.
    px, py = xc[board_cells[:, 0]], yc[board_cells[:, 1]]
    img_fp = np.zeros(grid.shape[:2], bool)
    img_cols = np.zeros((0, 2), np.int64)
    if stack:
        img_fp = (owner == board_k).any(axis=2) if board_k >= 0 else img_fp
        img_cols = np.argwhere(img_fp)
    ix, iy = xc[img_cols[:, 0]], yc[img_cols[:, 1]]
    # Connectivity matters when reusing a saved finite-element map.
    # Retain the previous hash for Standard, including on older projects.
    mesh_key = () if elements is None else (elements,)
    key = _map_key(xy, px, py, on_top, ix, iy, np.asarray(stack), *mesh_key)
    if weights is None or weights.key != key:
        if triangulation is None and len(board_cells):
            triangulation = node_triangles()

        def samples(x, y):
            return NodeWeights(xy, x, y, tri=triangulation, elements=elements)

        weights = _Weights(key, samples(px[on_top], py[on_top]), samples(px[~on_top], py[~on_top]),
                           samples(ix, iy) if stack else None)
    top_weights, bottom_weights, img_weights = weights.top, weights.bottom, weights.image
    # At most one map per live mesh. No air state or Delaunay object is
    # retained, and a saved result already holds its own copy of the map.
    if len(px) + len(ix) <= 100_000:
        cache["air_weights"] = (hint, weights)
    triangulation = None
    # Radiation by view factor (fyta.cfd.radiation): from each board patch,
    # what it sees; the sides as walls (their temperature) or open (the
    # room's surroundings).
    rad = bool(getattr(settings, "radiation", True))
    t_open = ambient_c if t_surround_c is None else float(t_surround_c)
    t_wall = ambient_c if wall_c is None else float(wall_c)
    side_c = [t_wall if region.face(sd) == WALL else t_open for sd in _FV_ORDER]
    f_above, f_below = _FV_ORDER.index("above"), _FV_ORDER.index("below")
    insulated_sides = [f for f, sd in enumerate(_FV_ORDER)
                       if region.face(sd) == INSULATED or (region.face(sd) == NEXT_BOARD
                                                           and sd != "above")]
    face_views = []
    fixed_faces = []
    body_views = []

    def node_surroundings(face, sc, seen):
        col = np.full(grid.shape[:2], np.nan)
        col[sc[:, 0], sc[:, 1]] = seen
        fallback = t_open if face.t_surround_c is None else float(face.t_surround_c)
        return np.where(np.isfinite(col), col, fallback).ravel()[node_columns]

    if rad:
        from fyta.cfd import radiation
        for face, sel, up in ((model.top, top_p, True), (model.bottom, bot_p, False)):
            sc = patches.solid[sel]
            if len(sc):
                if not stack and not insulated_sides:
                    clear = radiation.clear_face(owner, sc, up, side_c)
                    if clear is not None:
                        fixed_faces.append((face, node_surroundings(face, sc, clear)))
                        continue
                z = (grid.zf[sc[:, 2] + 1] + 1e-6) if up else (grid.zf[sc[:, 2]] - 1e-6)
                pts = np.column_stack([xc[sc[:, 0]], yc[sc[:, 1]], z])
                view = radiation.trace(grid, pts, up, region=(lo, hi), on_card=device == "gpu")
                face_views.append((face, sc, view))
    # Each part body's look-out for radiation: the middle of its top (or of
    # its underside, for a body under the board), what it sees through the
    # grid from there standing for what the whole body sees.
    body_starts: list[tuple[str, np.ndarray, bool]] = []
    body_cells = {k: np.flatnonzero(owner == k) for k in body_of}
    for k, des in body_of.items():
        if not rad:
            break
        cells = np.column_stack(np.unravel_index(body_cells[k], owner.shape))
        if not len(cells):
            continue
        cx = float(np.mean(xc[cells[:, 0]]))
        cy = float(np.mean(yc[cells[:, 1]]))
        z_top = float(grid.zf[cells[:, 2].max() + 1])
        z_bot = float(grid.zf[cells[:, 2].min()])
        up = z_top > 0.0
        body_starts.append((des, np.array([cx, cy, (z_top + 1e-6) if up else (z_bot - 1e-6)]),
                            up))
    if rad:
        for up in (True, False):
            group = [(des, pt) for des, pt, u in body_starts if u == up]
            if group:
                pts = np.array([pt for _d, pt in group])
                view = radiation.trace(grid, pts, up, region=(lo, hi), on_card=device == "gpu")
                body_views.append((group, view))
    so = owner[tuple(patches.solid.T)]
    part_patches = {k: np.flatnonzero(so == k) for k in (*body_of, *sink_of)}
    air_res = start_from(start, case, flow, ambient_c)
    air_out = (start_from(start, nest.outer, flow, ambient_c, outer=True)
               if nest is not None and air_res is not None else None)
    warm = air_res is not None
    if warm:
        say("Starting from the last run's air")
    history: list[float] = []
    track: list[np.ndarray] = []
    trace: list[tuple[float, int, bool, np.ndarray]] = []
    stopped = "limit"
    # Standard stops on the change still to come. A mean needs the air of
    # every exchange in its window, and the readings of as many.
    estimate = quality.estimates
    kept = max(2 * window, MEAN_WINDOWS[-1]) if estimate else 2 * window
    samples: deque[list[np.ndarray]] | None = deque(maxlen=MEAN_WINDOWS[-1]) if estimate else None
    body_row = {des: i for i, des in enumerate(body_of.values())}
    sink_row = {des: len(body_row) + i for i, des in enumerate(sink_of.values())}
    averaged = 0
    air_its = 0
    exchanges = 0

    def blend(old, new):
        if old is None:
            return new
        return old + relax * (np.asarray(new) - np.asarray(old))

    air_iter_max = int(getattr(settings, "air_max_iterations", air_iter_max) or air_iter_max)
    # Most presets retain the original exchange cap. Fine on a stack
    # reuses the steps left over when a stretch of air converged early.
    max_exchanges = (air_iter_max if quality.count_air_steps
                     else max(1, air_iter_max // max(every, 1)))
    fan = (inlet is not None and getattr(settings, "air_input", "") == "fan"
           and len(getattr(settings, "fan_curve", [])) >= 2)
    fan_q = float(settings.flow_m3_h or 0.0) if fan else 0.0
    card_session = None
    if device == "gpu" and not fan:
        from fyta.cfd.gpu_fv3d import CoupledSession
        card_session = CoupledSession(cancel_raises=True, pin_snapshots=max_exchanges > 2)
    alpha_u = 0.7
    turbulence = str(getattr(settings, "air_turbulence", "laminar"))
    lvel = None
    if turbulence == "lvel":
        from fyta.cfd.turbulence import FixedWalls
        lvel = FixedWalls()
    varprop = bool(getattr(settings, "air_variable_properties", True))

    def give_back(air_res) -> None:
        """Steps 3 and 4: what the air solve says to the board model."""
        # 3. Each patch's conductance and air temperature (the conductance
        # with the air's conductivity at that temperature, as the air solve
        # had it, when its properties follow the temperature).
        t_air = air_res.T[tuple(patches.air.T)]
        if varprop:
            k_ratio = fv3d.air_properties(t_air, case.fluid)[2] / case.fluid.k
            patches.k = patches.k_fixed * k_ratio
        # 4. To the board model: per column, then per node.
        top.update(patches.k, t_air, ambient_c, blend)
        if not stack:
            bottom.update(patches.k, t_air, ambient_c, blend)
        else:
            # The next board's face over this one gives the air what this
            # board's back face gives the channel behind it: that heat is
            # this board's back face's (its conductance to the air beside
            # the next board, and that air's temperature, column by column).
            kz = grid.shape[2] - 1
            dz_m = float(grid.zf[-1] - grid.zf[-2]) * 1e-3
            t_img_air = air_res.T[:, :, kz]
            k_img = (fv3d.air_properties(t_img_air, case.fluid)[2] if varprop
                     else np.full(t_img_air.shape, float(case.fluid.k)))
            h_img = np.where(img_fp, k_img / (0.5 * dz_m), 0.0)
            bottom.apply(h_img.ravel(), (t_img_air - ambient_c).ravel(), blend)
        # This exchange's own values, before relaxation, for a mean over
        # several (mean_air): NaN where an exchange gave none.
        seen_faces = []
        own = np.full((len(body_of) + len(sink_of), 3), np.nan)
        if rad:
            for face, fixed in fixed_faces:
                face.solved_t_sur = fixed
            for face, sc, view in face_views:
                seen = view.surroundings(air_res.T, side_c)
                seen_faces.append(seen)
                face.solved_t_sur = node_surroundings(face, sc, seen)
            for group, view in body_views:
                seen_b = view.surroundings(air_res.T, side_c)
                for (des, _pt), tsur in zip(group, seen_b, strict=True):
                    b = fem_bodies.get(des)
                    if b is not None and np.isfinite(tsur):
                        b.solved_t_sur = float(tsur)
                        own[body_row[des], 2] = float(tsur)
        for k, des in body_of.items():
            b = fem_bodies.get(des)
            if b is None:
                continue
            sel = part_patches[k]
            g_sum = float(patches.k[sel].sum())
            rise = (float((patches.k[sel] * t_air[sel]).sum()) / g_sum - ambient_c
                    if g_sum > 0 else 0.0)
            own[body_row[des], :2] = g_sum, rise
            b.solved_g = float(blend(b.solved_g, g_sum))
            b.solved_air_rise = float(blend(b.solved_air_rise, rise))
        for k, des in sink_of.items():
            sn = fem_sinks.get(des)
            if sn is None:
                continue
            if k in conducting:
                # The base's temperature over the part, from the grid; its
                # conductance to the room's air: the heat over that rise.
                contact, wv, _v = conducting[k]
                t_base = float((air_res.T.flat[contact] * wv).sum() / wv.sum())
                q_in = float((case.q.flat[contact] * wv * 1e-9).sum())
                if t_base - ambient_c > 0.05 and q_in > 0:
                    own[sink_row[des], :2] = q_in / (t_base - ambient_c), 0.0
                    sn.solved_g = float(blend(sn.solved_g, q_in / (t_base - ambient_c)))
                    sn.solved_air_rise = 0.0
                    sn.solved_conducting = True
                continue
            sel = part_patches[k]
            g_sum = float(patches.k[sel].sum())
            rise = (float((patches.k[sel] * t_air[sel]).sum()) / g_sum - ambient_c
                    if g_sum > 0 else 0.0)
            own[sink_row[des], :2] = g_sum, rise
            sn.solved_g = float(blend(sn.solved_g, g_sum))
            sn.solved_air_rise = float(blend(sn.solved_air_rise, rise))
        if samples is not None and top.raw is not None and bottom.raw is not None:
            samples.append([*top.raw, *bottom.raw, own, *seen_faces])

    def mean_air(count: int) -> None:
        """Give the board the mean of the last *count* exchanges' air, where
        its own answer wanders with a plume or wake that never settles."""
        assert samples is not None
        rows = list(samples)[-count:]
        h_top, rise_top, h_bot, rise_bot, own, *seen_faces = (
            np.mean([row[i] for row in rows], axis=0) for i in range(len(rows[0])))
        top.put(h_top, rise_top)
        bottom.put(h_bot, rise_bot)
        for (face, sc, _view), seen in zip(face_views, seen_faces, strict=True):
            face.solved_t_sur = node_surroundings(face, sc, seen)
        for des, i in (*body_row.items(), *sink_row.items()):
            node = fem_bodies.get(des) if i < len(body_of) else fem_sinks.get(des)
            g, rise, t_sur = own[i]
            if node is None or not np.isfinite(g):
                continue                # not in every exchange: as it was left
            node.solved_g, node.solved_air_rise = float(g), float(rise)
            if np.isfinite(t_sur):
                node.solved_t_sur = float(t_sur)

    def boundary() -> list[np.ndarray]:
        """The relaxed boundary the board model has now, for Trend."""
        own = [getattr(node, name) for node in (*fem_bodies.values(), *fem_sinks.values())
               for name in ("solved_g", "solved_air_rise")]
        return [*(np.array(a, float) for a in (*top.state(), *bottom.state())),
                np.array([np.nan if v is None else v for v in own], float)]

    def set_boundary(state: list[np.ndarray]) -> None:
        top.restore(state[0], state[1])
        bottom.restore(state[2], state[3])
        for i, node in enumerate((*fem_bodies.values(), *fem_sinks.values())):
            g, rise = state[4][2 * i:2 * i + 2]
            if np.isfinite(g) and np.isfinite(rise):
                node.solved_g, node.solved_air_rise = max(float(g), 0.0), float(rise)

    if warm:
        # The board model starts from the last run's air too (not from
        # the correlations), else its first exchange jumps as far as a
        # cold run's; a conducting sink from its last conductance (its heat
        # into the grid is not set until the loop).
        assert start is not None
        for k, des in sink_of.items():
            sn = fem_sinks.get(des)
            g_last = getattr(start, "sink_g", {}).get(des)
            if k in conducting and sn is not None and g_last is not None:
                sn.solved_g, sn.solved_air_rise, sn.solved_conducting = g_last, 0.0, True
        give_back(air_res)
    if warm or result is None:
        result = model.solve(ambient_c, workspace=workspace, tol_k=tol_k, t_surround_c=t_surround_c)

    predictor = None
    if quality.accelerate_stack and stack and stable and not warm:
        from fyta.cfd.preview import StackPreview
        predictor = StackPreview(fine=quality.check_stack)
        if quality.check_stack:
            # Measure the change between actual wall updates. Damping the
            # returned air temperatures obscures the rate of warming.
            relax = 1.0
        say(f"{quality.label}: estimating intermediate wall temperatures between stacked boards")
    trend = (Trend(max(quality.remaining_floor_k, 0.05))
             if quality.follow_trend and predictor is None else None)
    # The trend is only followed where the air beside the board moves as
    # one, which no wake does: five exchanges then show a fall.
    least = 8
    wander = False
    jumped = 0
    for exchanges in range(1, max_exchanges + 1):
        remaining = air_iter_max - air_its
        if remaining <= 0:
            # Out of air iterations before this exchange began.
            exchanges -= 1
            break
        if card_session is not None and exchanges == max_exchanges:
            # The last possible answer needs ordinary host arrays anyway.
            card_session.pin_snapshots = False
        allowance, board_tol = quality.exchange(every * (WANDER_STRETCH if wander else 1),
                                                remaining, tol_k,
                                                history[-1] if history else None)
        # 2. The solids held at the board model's temperatures.
        tfix = np.full(grid.shape, np.nan)
        if len(board_cells):
            vals = np.empty(len(board_cells))
            vals[on_top] = top_weights(result.t_nodes[0])
            vals[~on_top] = bottom_weights(result.t_nodes[n_layers - 1])
            tfix[tuple(board_cells.T)] = vals
        for k, des in body_of.items():
            tb = result.bodies_c.get(des)
            if tb is None:
                # No body node (a part the board model does not give one):
                # the board's temperature under it, as the solids' default.
                tb = float(np.nanmean(tfix[owner == board_k])) if len(board_cells) else ambient_c
            tfix.ravel()[body_cells[k]] = tb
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
                contact, _wv, v_c = conducting[k]
                q.flat[contact] = max(q_conv, 0.0) / v_c
                continue
            tfix[owner == k] = sr.t_c if sr is not None else ambient_c
        case.tfix = tfix
        case.q = q
        t_top_mean = float(np.mean(result.t_nodes[0]))
        t_bot_mean = float(np.mean(result.t_nodes[n_layers - 1]))
        for f in insulated_sides:
            side_c[f] = 0.5 * (t_top_mean + t_bot_mean)   # (its radiation: as the board)
        if stack and img_weights is not None:
            side = case.sides[f_above]
            side.t[img_cols[:, 0], img_cols[:, 1]] = img_weights(result.t_nodes[n_layers - 1])
            side.t_fixed[img_cols[:, 0], img_cols[:, 1]] = True
            # radiation: the top face sees the next board's back face, the
            # back face the board behind's parts side
            side_c[f_above] = t_bot_mean
            side_c[f_below] = t_top_mean
            if rad:
                # the back face sees the board behind's parts side: this
                # board's top face, node by node
                model.bottom.solved_t_sur = np.asarray(result.t_nodes[0], float).copy()
        stop = (lambda: (check(), False)[1]) if check else None

        def run_air(init_in, init_out, alpha, stop=stop, allowance=allowance):
            nonlocal device
            if nest is None:
                try:
                    return fv3d.solve(case, max_iter=allowance, tol=quality.air_tol, init=init_in,
                                      alpha_u=alpha, should_stop=stop, turbulence=turbulence,
                                      precision=precision, device=device,
                                      variable_properties=varprop, lvel=lvel,
                                      _card=card_session, draft_pressure=quality.thin_pressure), None
                except Exception as exc:
                    from fyta.analysis import Cancelled
                    if device != "gpu" or isinstance(exc, Cancelled):
                        raise
                    # The card failed (its memory, its driver, a kernel that
                    # would not build): the rest of the run on the processor.
                    log.warning("Solved air: the graphics card failed (%s: %s); "
                                "carrying on on the processor", type(exc).__name__, exc)
                    say("The graphics card failed; carrying on on the processor")
                    if card_session is not None:
                        card_session.clear()
                    if workspace.board_gpu is not None:
                        workspace.board_gpu.disable()
                    device = "cpu"
                    return run_air(init_in, init_out, alpha, stop)
            return nest.solve(allowance, init_in, init_out, tol=quality.air_tol, alpha_u=alpha,
                              turbulence=turbulence, should_stop=stop, precision=precision,
                              device=device, variable_properties=varprop, lvel=lvel)

        def bad(r_in, r_out) -> bool:
            return not (np.isfinite(r_in.T).all()
                        and (r_out is None or np.isfinite(r_out.T).all()))

        left = min(max_exchanges - exchanges, (remaining - allowance) // max(1, every))
        ready = predictor is None or predictor.apply(case, exchanges, left)
        new_air, new_out = run_air(air_res, air_out, alpha_u)
        if bad(new_air, new_out) and predictor is not None and predictor.restore(case):
            say("Retrying with measured board temperatures")
            new_air, new_out = run_air(air_res, air_out, alpha_u)
        if bad(new_air, new_out) and warm and air_its == 0:
            # The last run's air was a bad start: from rest instead.
            say("The last run's air did not suit this one; starting the air from rest")
            air_res, air_out, warm = None, None, False
            new_air, new_out = run_air(None, None, alpha_u)
        if bad(new_air, new_out):
            # Diverged: back to the last good state, gentler from now on.
            if trend is not None:
                trend.off = True
            alpha_u *= 0.6
            say(f"The air diverged; again from the last good state with momentum relaxed to "
                f"{alpha_u:.2f}")
            if alpha_u < 0.2:
                raise AirDiverged("The solved air diverged. A coarser grid (Conditions: Air "
                                  "model) or the correlations will run.")
            new_air, new_out = run_air(air_res, air_out, alpha_u)
            if bad(new_air, new_out):
                raise AirDiverged("The solved air diverged. A coarser grid (Conditions: Air "
                                  "model) or the correlations will run.")
        air_res, air_out = new_air, new_out
        if fan and inlet is not None:
            if nest is not None and air_out is not None:
                fan_q = _fan_step(nest.outer, nest.grids.outer, air_out, inlet, settings,
                                  fan_q, say)
                f_in = _FV_ORDER.index(inlet)
                if not nest.grids.nested[f_in] and (case.sides[f_in].kind == fv3d.INLET).any():
                    case.sides[f_in].vn[:] = nest.outer.sides[f_in].vn.flat[0]
            else:
                fan_q = _fan_step(case, grid, air_res, inlet, settings, fan_q, say)
        air_its += air_res.iterations
        give_back(air_res)
        if trend is not None and (ahead := trend.next(exchanges, boundary())) is not None:
            set_boundary(ahead)
            # The readings jump with it. Judge the stop on those that follow.
            track.clear()
            least, wander, jumped = 5, False, exchanges
            say(f"Following the trend in the air beside the board after exchange {exchanges}")
        # 5. Start from the last exchange. Draft takes one nonlinear pass
        # while the board is still moving. Before accepting a stop, finish
        # the board solve and recheck with its actual temperatures.
        last = exchanges == max_exchanges or air_its >= air_iter_max
        preview = quality.single_board_pass and not last
        if last:
            board_tol = tol_k
        while True:
            new = model.solve(ambient_c, workspace=workspace, tol_k=board_tol,
                              t_surround_c=t_surround_c,
                              start=getattr(model, "last_rise", None),
                              **({"max_iter": 1, "preview": True} if preview else {}))
            change = _exchange_change(new, result, workspace.kernels)
            converged = ready and change < couple_tol_k and air_res.converged
            temperatures = watched(new)
            if estimate:
                how = (stop_test([*track, temperatures], [*history, change], ambient_c,
                                 quality.remaining_share, quality.remaining_floor_k,
                                 least=least, slow=trend.slow if trend is not None else 0.0,
                                 means=wander)
                       if ready else None)
                steady = how is not None
                converged = converged and how == 0
                averaged = how or 0
            else:
                steady = ready and settled([*track, temperatures], ambient_c, window=window,
                                           share=quality.settle_share,
                                           floor_k=quality.settle_floor_k)
            if not (converged or steady) or (board_tol == tol_k and (not preview or new.converged)):
                break
            preview = False
            board_tol = tol_k
        result = new
        history.append(change)
        trace.append((time.perf_counter() - t0, air_its, bool(air_res.converged), readings(new)))
        say(f"exchange {exchanges}: largest change {change:.3g} K ({air_res.iterations} air "
            f"iterations, mass {air_res.history[-1][0]:.1e})")
        if on_step is not None:
            on_step(exchanges, change)
        if check is not None:
            check()
        # Converged: the board stopped moving and the air converged in this
        # stretch (it stopped before its iterations ran out). Settled: the
        # board's temperatures, averaged over the exchanges, stopped moving.
        if converged:
            stopped = "converged"
            break
        # Only the last two windows enter any stopping or reporting test.
        # Bound storage and copying on long checks of slowly warming stacks.
        track.append(temperatures)
        if len(track) > kept:
            del track[:-kept]
        if steady:
            stopped = "settled"
            say(f"The board settled after {air_its} air iterations")
            break
        averaged = 0
        # The readings turn back after an extrapolation while the air
        # catches up. That is no wake.
        if (estimate and not wander and (not jumped or exchanges - jumped >= 16)
                and room_for_mean(air_iter_max - air_its, every)
                and wandering(track, ambient_c, quality.remaining_share,
                              quality.remaining_floor_k)):
            wander = True
            say(f"The board's temperatures wander. Exchanging every "
                f"{WANDER_STRETCH * every} air iterations to follow their mean")
    if averaged:
        say(f"The board's temperatures wander. Solving it against the mean air of the last "
            f"{averaged} exchanges")
        mean_air(averaged)
        result = model.solve(ambient_c, workspace=workspace, tol_k=tol_k,
                             t_surround_c=t_surround_c, start=getattr(model, "last_rise", None))
    assert air_res is not None
    if card_session is not None:
        card_session.finish(air_res)
    # The views read each face's local air from the result (as a warming
    # stream's): the solved air beside each node, where it touches air.
    for name, face in (("top", model.top), ("bottom", model.bottom)):
        if face.solved_air_rise is not None:
            result.air_c[name] = ambient_c + np.asarray(face.solved_air_rise, dtype=np.float64)
    workspace.finish_report(result)
    _room_coefficients(model, result, ambient_c)
    sink_g = {des: float(fem_sinks[des].solved_g) for k, des in sink_of.items()
              if k in conducting and des in fem_sinks and fem_sinks[des].solved_g is not None}
    sol = AirSolution(grid, region, case, air_res, exchanges, history, air_its,
                      time.perf_counter() - t0, flow, sink_g, stopped, nested,
                      nest.outer if nest is not None else None, air_out, quality.name, device,
                      weights, board_cells=len(board_cells),
                      reading_names=reading_names(result, n_layers), trace=trace,
                      averaged=averaged)
    if stopped == "settled" and (averaged or not estimate):
        sol.settling = _settling_range(result, track, averaged // 2 if averaged else window)
    solver = workspace.board_gpu
    # Keep the levels for a rerun after an edit (board_on_card).
    if (solver is not None and not solver.disabled and result.method == "gpu-pcg"
            and _board_cache.keep(model, solver)):
        kept_board.append(solver)
    if stopped == "limit":
        log.warning("The solved air had not settled after %d air iterations (last change "
                    "%.3g K).", air_its, history[-1] if history else float("nan"))
    return result, sol
