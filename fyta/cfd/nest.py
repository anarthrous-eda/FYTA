"""A fine grid round the board nested in a coarse one over the air region:
local refinement, with the one structured solver (:mod:`fyta.cfd.fv3d`)
on each grid.

A Cartesian grid's fine lines run the whole way across the region, so most
of its cells are fine slivers far from any part. Nested, the fine grid
(:attr:`fyta.cfd.mesh.Nested.inner`) covers only a box round the solids
and the coarse grid (``outer``) the rest; on the fixture board that is a
third of the cells.

**How the two talk** (overlapping grids, the usual "two-way nesting"):

* The coarse grid covers the whole region. Its cells in the *hole* (the fine
  box less one coarse cell's overlap) take the fine grid's answer: each such
  cell is a block of fine cells (the coarse lines there are a subset of the
  fine ones), so its temperature is their volume mean and each face's
  velocity their flux mean (:meth:`Nest.restrict`). Those cells are given,
  not solved (``Case3D.ufix``, ``tfix``).
* The fine grid's nested sides take the coarse grid's air
  (:meth:`Nest.boundary`), face by face: where the coarse grid's air comes
  in, its velocity (an inlet); where it goes out, its pressure (an opening,
  the fine grid finding the flow itself); everywhere the temperature of the
  air coming in and the velocity along the side. All velocities given made
  the plume fight the coarse grid's lagged one, and all openings let the
  air coming in through a coarse grid's side run away: the two together
  are the usual stable pair.
* The two are solved by turns, a few iterations each (:meth:`Nest.solve`),
  until both settle.

The fine box's sides are in still air or the board's plume, where the
coarse grid is good enough; the margins (:data:`fyta.cfd.mesh.NEST_MARGIN_MM`)
keep them clear of the parts.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from functools import cached_property
from itertools import product

import numpy as np

from fyta.cfd import fv3d
from fyta.cfd._interpolation import axis_terms
from fyta.cfd.mesh import Nested

#: Iterations of each grid per turn.
TURN_INNER = 10
TURN_OUTER = 10
#: Each value passed between the grids moves this share of the way to its
#: new value per turn: undamped, the fine grid's flow drives the coarse
#: grid's pressure round the box, which drives it harder, and the pair
#: runs away.
NEST_RELAX = 0.5


def _centres(f: np.ndarray) -> np.ndarray:
    return 0.5 * (f[1:] + f[:-1])


class _Plane:
    """Trilinear interpolation from a fixed grid onto one fine boundary.

    Keep the eight corners in x, y, z product order, including zero weights,
    so both extrapolation and roundoff match RegularGridInterpolator.
    """

    def __init__(self, axes: list[np.ndarray], targets: list[np.ndarray], normal: int):
        shape = tuple(map(len, axes))
        pairs = [axis_terms(axis, pts, extrapolate=True)
                 for axis, pts in zip(axes, targets, strict=True)]
        self.terms: list[tuple[np.ndarray, np.ndarray]] = []
        for (ix, wx), (iy, wy), (iz, wz) in product(*pairs):
            index = np.ravel_multi_index(np.ix_(ix, iy, iz), shape)
            x, y, z = np.ix_(wx, wy, wz)
            self.terms.append((index.squeeze(normal), (x * y * z).squeeze(normal)))

    def __call__(self, values: np.ndarray) -> np.ndarray:
        flat = values.ravel()
        out = np.zeros_like(self.terms[0][1])
        for index, weight in self.terms:
            out += flat[index] * weight
        return out


def _block_mean(arr: np.ndarray, weights: list[np.ndarray], starts: list[np.ndarray | None]
                ) -> np.ndarray:
    """*arr* averaged over blocks: along each axis with *starts* (None: kept
    as it is) the blocks begin at those indices, weighted by *weights* (each
    axis's cell sizes; ones where kept)."""
    num = arr
    den = np.ones_like(arr)
    for a in range(3):
        w = weights[a]
        shape = [1, 1, 1]
        shape[a] = len(w)
        wb = w.reshape(shape)
        num = num * wb
        den = den * wb
    for a in range(3):
        st = starts[a]
        if st is None:
            continue
        num = np.add.reduceat(num, st, axis=a)
        den = np.add.reduceat(den, st, axis=a)
    return num / den


def _blend(old: np.ndarray | None, new: np.ndarray, relax: float) -> np.ndarray:
    if old is None or old.shape != new.shape:
        return new
    ok = np.isfinite(old) & np.isfinite(new)
    return np.where(ok, old + relax * (new - old), new)


@dataclass
class Nest:
    """The two grids' cases and how their answers pass between them."""
    grids: Nested
    inner: fv3d.Case3D
    outer: fv3d.Case3D
    relax: float = NEST_RELAX

    # --- fine to coarse ---------------------------------------------------------

    def restrict(self, res: fv3d.Result3D) -> None:
        """The coarse cells of the hole take the fine answer *res*."""
        g, o = self.grids, self.outer
        fi = (self.inner.xf, self.inner.yf, self.inner.zf)
        di = [np.diff(f) for f in fi]
        maps = g.maps
        (h0x, h1x), (h0y, h1y), (h0z, h1z) = g.hole
        if h1x <= h0x or h1y <= h0y or h1z <= h0z:
            return
        # the hole's cells as blocks of fine cells: block starts per axis
        hole = ((h0x, h1x), (h0y, h1y), (h0z, h1z))
        cell_starts: list[np.ndarray | None] = []
        cell_sl = []
        for a in range(3):
            q0 = hole[a][0] - g.box[a][0]
            q1 = hole[a][1] - g.box[a][0]
            m = maps[a]
            cell_sl.append(slice(int(m[q0]), int(m[q1])))
            cell_starts.append(np.asarray(m[q0:q1] - m[q0], np.int64))
        sub = tuple(cell_sl)
        wts = [di[a][cell_sl[a]] for a in range(3)]
        tfix = np.full(o.shape, np.nan)
        tfix[h0x:h1x, h0y:h1y, h0z:h1z] = _block_mean(res.T[sub], wts, cell_starts)
        o.tfix = _blend(o.tfix, tfix, self.relax)
        # each axis's faces of the hole's cells: the fine faces they lie on,
        # the flux mean over the blocks across
        ufix = []
        vel = (res.u, res.v, res.w)
        for a in range(3):
            shape = list(o.shape)
            shape[a] += 1
            arr = np.full(shape, np.nan)
            q0 = hole[a][0] - g.box[a][0]
            q1 = hole[a][1] - g.box[a][0]
            faces = np.asarray(maps[a][q0:q1 + 1], np.int64)     # fine face indices
            idx: list = list(sub)
            idx[a] = faces
            part = vel[a][tuple(idx)]
            w = [wts[0], wts[1], wts[2]]
            w[a] = np.ones(len(faces))
            st: list[np.ndarray | None] = [cell_starts[0], cell_starts[1], cell_starts[2]]
            st[a] = None
            val = _block_mean(part, w, st)
            sl = [slice(h0x, h1x), slice(h0y, h1y), slice(h0z, h1z)]
            sl[a] = slice(hole[a][0], hole[a][1] + 1)
            arr[tuple(sl)] = val
            old = o.ufix[a] if o.ufix is not None else None
            ufix.append(_blend(old, arr, self.relax))
        o.ufix = ufix

    # --- coarse to fine ---------------------------------------------------------

    @cached_property
    def _planes(self) -> dict[tuple[int, int | None], _Plane]:
        """The grids do not move between turns. Pressure and temperature
        sample the same centres, velocities their staggered faces."""
        o, c = self.outer, self.inner
        fo = (o.xf, o.yf, o.zf)
        fc = (c.xf, c.yf, c.zf)
        co = [_centres(f) for f in fo]
        cc = [_centres(f) for f in fc]
        planes = {}
        for f, nested in enumerate(self.grids.nested):
            if not nested:
                continue
            n = f // 2
            for stag in (None, 0, 1, 2):
                axes = [fo[a] if a == stag else co[a] for a in range(3)]
                targets = [fc[a] if a == stag else cc[a] for a in range(3)]
                targets[n] = fc[n][-1:] if f % 2 else fc[n][:1]
                planes[f, stag] = _Plane(axes, targets, n)
        return planes

    def boundary(self, res: fv3d.Result3D) -> None:
        """The fine grid's nested sides take the coarse answer *res*."""
        c = self.inner
        fc = (c.xf, c.yf, c.zf)
        vel = (res.u, res.v, res.w)
        if c.ufix is None:
            c.ufix = [np.full((len(fc[0]) - 1 + (a == 0), len(fc[1]) - 1 + (a == 1),
                               len(fc[2]) - 1 + (a == 2)), np.nan) for a in range(3)]
        for f, nested in enumerate(self.grids.nested):
            if not nested:
                continue
            side = c.sides[f]
            n, hi = f // 2, f % 2 == 1
            un = self._planes[f, n](vel[n])
            side.kind[:] = fv3d.NESTED
            side.vn = _blend(side.vn, -un if hi else un, self.relax)      # into the box
            # in: the coarse grid's velocity; out: open (free)
            plane: list = [slice(None)] * 3
            plane[n] = -1 if hi else 0
            given = np.where(side.vn > 0.0, -side.vn if hi else side.vn, np.nan)
            c.ufix[n][tuple(plane)] = given
            side.t = _blend(side.t, self._planes[f, None](res.T), self.relax)
            side.p = _blend(side.p, self._planes[f, None](res.p), self.relax)
            for a in range(3):
                if a == n:
                    continue
                vals = self._planes[f, a](vel[a])
                c.side_vt[(f, a)] = _blend(c.side_vt.get((f, a)), vals, self.relax)

    # --- the solve --------------------------------------------------------------

    def solve(self, max_iter: int, init_in: fv3d.Result3D | None,
              init_out: fv3d.Result3D | None, *, tol: float = 1e-5, alpha_u: float = 0.7,
              turbulence: str = "laminar", turn_inner: int = TURN_INNER,
              turn_outer: int = TURN_OUTER, precision: str = "double", device: str = "cpu",
              should_stop: Callable[[], bool] | None = None,
              variable_properties: bool = False, lvel=None
              ) -> tuple[fv3d.Result3D, fv3d.Result3D]:
        """``(fine, coarse)`` answers after *max_iter* fine iterations (or
        both converged), solving the two by turns from *init_in* /
        *init_out*. The fine one's ``iterations`` is all of them, its
        ``converged`` whether both converged on the last turn."""
        res_in, res_out = init_in, init_out
        done = 0
        conv = False
        history: list[tuple[float, float, float]] = []
        while done < max_iter:
            if res_in is not None:
                self.restrict(res_in)
            res_out = fv3d.solve(self.outer, max_iter=turn_outer, tol=tol, init=res_out,
                                 alpha_u=alpha_u, turbulence=turbulence, should_stop=should_stop,
                                 precision=precision, variable_properties=variable_properties,
                                 lvel=lvel)
            if not np.isfinite(res_out.T).all():
                return res_out if res_in is None else res_in, res_out
            self.boundary(res_out)
            n = min(turn_inner, max_iter - done)
            res_in = fv3d.solve(self.inner, max_iter=n, tol=tol, init=res_in, alpha_u=alpha_u,
                                turbulence=turbulence, should_stop=should_stop,
                                precision=precision, device=device,
                                variable_properties=variable_properties, lvel=lvel)
            done += res_in.iterations
            history += res_in.history
            if not np.isfinite(res_in.T).all():
                break
            conv = res_in.converged and res_out.converged
            if conv:
                break
            if should_stop is not None and should_stop():
                break
        assert res_in is not None and res_out is not None
        res_in.iterations = done
        res_in.converged = conv
        res_in.history = history or res_in.history
        return res_in, res_out
