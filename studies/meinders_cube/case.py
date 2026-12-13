"""Meinders' heated cube in a turbulent channel (E.R. Meinders, PhD thesis,
TU Delft 1998, chapters 3 and 5; Meinders, Hanjalic & Martinuzzi, J. Heat
Transfer 121, 1999): FYTA's solved air against a measured case.

**The experiment** (thesis, with its page numbers):

* a channel 51 mm high (D) and 600 mm wide, air at 20 - 21 C (p. 39, 147);
* a 15 mm cube (H) on the floor; a copper core held at 75.0 C under a
  1.5 mm epoxy mantle of 0.24 W/m K on the top and four sides (p. 43 - 44,
  147); the base plate 0.33 W/m K (p. 41);
* the floor's boundary layer tripped 75 cm upstream: turbulent and
  developing at the cube (Re_theta = 660, u_tau = 0.25 m/s), the roof's
  laminar; the core air about 5.0 m/s at Re_H = 4440 (bulk 4.47 m/s;
  p. 123 - 124, Fig. 5.2, 5.3);
* each face's convective heat transfer coefficient, radiation taken out,
  over the face's mean surface temperature less the inlet air's (eq. 3.5,
  5.6; p. 45 - 46, 156), at Re_H 2750 - 4970 (Fig. 5.41).

:data:`MEASURED` is read off Fig. 5.41 (the thesis gives no table): its
markers' centres against the log axis's ticks, to about 1.5 %.

**The model**: the channel from 4 H upstream of the cube to 10 H
downstream, 8 H wide with symmetry sides (the channel is 40 H wide), no
gravity (the thesis: buoyancy negligible at these Re). The inflow is the
measured profile's shape: a 1/7-power turbulent layer 22 mm thick on the
floor and a laminar one 9 mm thick on the roof, scaled to the bulk speed
(which puts the core at the measured 5.0 m/s at Re 4440). The copper core
is held at 75 C, the epoxy conducts; the floor is adiabatic.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from fyta.cfd import fv3d, mesh
from fyta.cfd.fv2d import Fluid

H_MM = 15.0
D_MM = 51.0
EPOXY_MM = 1.5
K_EPOXY = 0.24
K_COPPER = 390.0
T_CORE_C = 75.0
T_AIR_C = 20.5
#: The inflow's layers (mm): the floor's turbulent (1/7 power), the roof's
#: laminar (parabolic).
DELTA_FLOOR_MM = 22.0
DELTA_ROOF_MM = 9.0

#: Fig. 5.41, read off (W/m^2 K): each face's and the cube's mean
#: coefficient. "side" at 4000 and 4970 is not readable beside the other
#: markers: worked out from the cube's mean and the other faces (area-
#: weighted), marked by SIDE_DERIVED.
MEASURED: dict[int, dict[str, float]] = {
    2750: {"front": 67.7, "top": 35.3, "side": 41.1, "back": 44.9, "cube": 46.8},
    3200: {"front": 72.2, "top": 40.9, "side": 47.9, "back": 51.8, "cube": 53.5},
    4000: {"front": 78.5, "top": 51.8, "side": 59.9, "back": 54.2, "cube": 60.9},
    4440: {"front": 84.1, "top": 55.2, "side": 66.8, "back": 60.0, "cube": 65.8},
    4970: {"front": 86.1, "top": 61.1, "side": 67.4, "back": 61.1, "cube": 68.6},
}
SIDE_DERIVED = (4000, 4970)
#: The reading's uncertainty, and the experiment's own (thesis ch. 3.2.4,
#: about 10 % on h; the magazine summary says the same).
READ_UNCERTAINTY = 0.015
MEASURED_UNCERTAINTY = 0.10


def inflow(y_mm: np.ndarray, u_bulk: float) -> np.ndarray:
    """The inflow speed (m/s) at heights *y_mm* above the floor, for the
    bulk speed *u_bulk*."""
    y = np.asarray(y_mm, float)
    shape = np.ones_like(y)
    fl = y < DELTA_FLOOR_MM
    shape[fl] = (np.maximum(y[fl], 0.0) / DELTA_FLOOR_MM) ** (1.0 / 7.0)
    yr = D_MM - y
    rf = yr < DELTA_ROOF_MM
    eta = np.maximum(yr[rf], 0.0) / DELTA_ROOF_MM
    shape[rf] = 2.0 * eta - eta * eta
    mean = (D_MM - DELTA_FLOOR_MM / 8.0 - DELTA_ROOF_MM / 3.0) / D_MM
    return u_bulk / mean * shape


@dataclass
class CubeCase:
    case: fv3d.Case3D
    grid: mesh.Grid3D
    re_h: float
    u_bulk: float


def build(re_h: float = 4440.0, *, fine_mm: float = 0.5, max_mm: float = 4.0,
          up_h: float = 4.0, down_h: float = 10.0, half_width_h: float = 4.0) -> CubeCase:
    """The channel and cube on a graded Cartesian grid (x along the flow,
    y up from the floor, z across; the cube's front face at x = 0)."""
    fl = Fluid.air(T_AIR_C, g=(0.0, 0.0, 0.0))
    nu = fl.mu / fl.rho
    u_bulk = re_h * nu / (H_MM * 1e-3)
    h, e = H_MM, EPOXY_MM
    cube = mesh.Solid("epoxy", (0.0, 0.0, -h / 2), (h, h, h / 2))
    core = mesh.Solid("copper", (e, 0.0, -h / 2 + e), (h - e, h - e, h / 2 - e))
    lo = (-up_h * h, 0.0, -half_width_h * h)
    hi = ((1.0 + down_h) * h, D_MM, half_width_h * h)
    # the floor and roof are walls (graded fine), the inlet, outlet and
    # sides not
    g = mesh.build(lo, hi, [cube, core], fine_mm=fine_mm, max_mm=max_mm,
                   walls=(False, False, True, True, False, False))
    xf, yf, zf = (np.asarray(f) * 1e-3 for f in (g.xf, g.yf, g.zf))
    nx, ny, nz = g.shape
    yc = 0.5 * (g.yf[1:] + g.yf[:-1])
    u_in = np.repeat(inflow(yc, u_bulk)[:, None], nz, axis=1)        # (ny, nz)
    sides = [
        fv3d.Side3D(np.full((ny, nz), fv3d.INLET, np.int64), u_in, np.full((ny, nz), T_AIR_C),
                    np.zeros((ny, nz), bool)),
        fv3d.Side3D.uniform((ny, nz), fv3d.OPENING, t=T_AIR_C),
        fv3d.Side3D.uniform((nx, nz), fv3d.WALL),          # floor, adiabatic
        fv3d.Side3D.uniform((nx, nz), fv3d.WALL),          # roof, adiabatic
        fv3d.Side3D.uniform((nx, ny), fv3d.SYMMETRY),
        fv3d.Side3D.uniform((nx, ny), fv3d.SYMMETRY),
    ]
    cs = fv3d.Case3D(xf, yf, zf, fl, sides)
    solid = g.owner >= 0
    cs.solid = solid.copy()
    cs.k = np.where(g.owner == 1, K_COPPER, np.where(g.owner == 0, K_EPOXY, fl.k))
    cs.tfix = np.where(g.owner == 1, T_CORE_C, np.nan)
    cs.zone = np.where(solid, 0, -1).astype(np.int64)        # one solid: they conduct
    return CubeCase(cs, g, re_h, u_bulk)


FACES = ("front", "back", "top", "side")


def face_coefficients(cc: CubeCase, res: fv3d.Result3D) -> dict[str, float]:
    """Each face's mean coefficient as the thesis defines it (eq. 5.6): the
    face's convective heat over its area, over its mean surface temperature
    less the inlet air's (W/m^2 K); "cube" over all five. Also the faces'
    mean surface temperature (C), as ``"T_<face>"``."""
    cs, g = cc.case, cc.grid
    k = res.k_eff if res.k_eff is not None else cs.k
    d = [np.diff(cs.xf), np.diff(cs.yf), np.diff(cs.zf)]
    solid = g.owner >= 0
    q_sum = dict.fromkeys(FACES, 0.0)
    dt_sum = dict.fromkeys(FACES, 0.0)
    a_sum = dict.fromkeys(FACES, 0.0)
    for ax in range(3):
        lo_sl = [slice(None)] * 3
        hi_sl = [slice(None)] * 3
        lo_sl[ax] = slice(None, -1)
        hi_sl[ax] = slice(1, None)
        s_lo, s_hi = solid[tuple(lo_sl)], solid[tuple(hi_sl)]
        for air_high in (True, False):
            m = (s_lo & ~s_hi) if air_high else (~s_lo & s_hi)
            idx = np.argwhere(m)
            if not len(idx):
                continue
            sc, ac = idx.copy(), idx.copy()
            if air_high:
                ac[:, ax] += 1
            else:
                sc[:, ax] += 1
            o1, o2 = (a for a in range(3) if a != ax)
            area = d[o1][sc[:, o1]] * d[o2][sc[:, o2]]
            hs, ha = 0.5 * d[ax][sc[:, ax]], 0.5 * d[ax][ac[:, ax]]
            ks, ka = k[tuple(sc.T)], k[tuple(ac.T)]
            ts, ta = res.T[tuple(sc.T)], res.T[tuple(ac.T)]
            q = area * (ts - ta) / (hs / ks + ha / ka)
            t_face = ts - q / area * hs / ks
            face = ("back" if air_high else "front") if ax == 0 else (
                "top" if ax == 1 else "side")
            if ax == 1 and not air_high:
                continue                      # (the floor: no such face)
            q_sum[face] += float(q.sum())
            dt_sum[face] += float(((t_face - T_AIR_C) * area).sum())
            a_sum[face] += float(area.sum())
    out = {f: q_sum[f] / dt_sum[f] for f in FACES if dt_sum[f] > 0}
    out["cube"] = sum(q_sum.values()) / sum(dt_sum.values())
    for f in FACES:
        if a_sum[f] > 0:
            out[f"T_{f}"] = T_AIR_C + dt_sum[f] / a_sum[f]
    return out
