"""Phase-0 cases for the solved-air prototype (fyta.cfd.fv2d), each with the
published answer it is checked against. Run ``python -m studies.cfd_engine.run``.

* **Cavity**: de Vahl Davis (1983), "Natural convection of air in a square
  cavity: a bench mark numerical solution", Int. J. Numer. Meth. Fluids 3,
  249-264: a square box, left wall hot, right cold, top and bottom
  adiabatic, Pr = 0.71. His values come from extrapolated finite
  differences (he gives them as within 1 % at Ra = 1e6); the later, more
  accurate solutions at Ra = 1e6 give Nu = 8.8251 (Hortmann, Peric and
  Scheuerer 1990, multigrid finite volumes) and 8.825 (Le Quere 1991,
  Computers & Fluids 20, 29-41, spectral), against de Vahl Davis's 8.800,
  as tabulated by Leal and Perez Guerrero (ENCIT 2000, paper S06P08,
  Table 1; https://www.abcm.org.br/anais/encit/2000/arquivos/s06/s06p08.pdf,
  read 12 Dec 2026).
* **Flat plate, forced**: a laminar boundary layer on an isothermal plate,
  Pohlhausen's similarity solution, Nu_x = 0.332 Re_x^1/2 Pr^1/3
  (Incropera eq. 7.23, Pr >= 0.6).
* **Vertical plate, natural**: Ostrach's similarity solution for an isothermal
  vertical plate in still air, Nu_x = (Gr_x / 4)^1/4 g(Pr) with
  g(Pr) = 0.75 Pr^1/2 / (0.609 + 1.221 Pr^1/2 + 1.238 Pr)^1/4
  (Incropera eq. 9.19, 9.20).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from fyta.cfd import fv2d
from fyta.cfd.fv2d import INLET, OPENING, SYMMETRY, WALL, Case2D, Fluid, Side

#: de Vahl Davis's benchmark (Table: Nu average on the hot wall, u_max on the
#: vertical mid-line and its height, v_max on the horizontal mid-line and its
#: x), velocities as u L / alpha.
#: Ra = 1e6's average Nu from the accurate solutions (see the module doc).
NU_1E6_ACCURATE = {"Hortmann et al. 1990": 8.8251, "Le Quere 1991": 8.825}

DE_VAHL_DAVIS = {
    1e3: {"nu": 1.118, "u_max": 3.649, "y": 0.813, "v_max": 3.697, "x": 0.178},
    1e4: {"nu": 2.243, "u_max": 16.178, "y": 0.823, "v_max": 19.617, "x": 0.119},
    1e5: {"nu": 4.519, "u_max": 34.73, "y": 0.855, "v_max": 68.59, "x": 0.066},
    1e6: {"nu": 8.800, "u_max": 64.63, "y": 0.850, "v_max": 219.36, "x": 0.0379},
}


def cavity(ra: float, n: int, s: float = 1.6, pr: float = 0.71) -> Case2D:
    """Dimensionless: L = 1, alpha = 1 (so velocities are u L / alpha),
    T 1 on the left, 0 on the right."""
    f = fv2d.stretched(0.0, 1.0, n, s)
    fl = Fluid(rho=1.0, mu=pr, cp=1.0, k=1.0, beta=1.0, g=(0.0, -ra * pr), t_ref=0.5)
    return Case2D(f.copy(), f.copy(), fl,
                  west=Side.uniform(n, WALL, t=1.0, t_fixed=True),
                  east=Side.uniform(n, WALL, t=0.0, t_fixed=True),
                  south=Side.uniform(n, WALL), north=Side.uniform(n, WALL))


def _peak(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """The maximum of *y* over *x*, refined by a parabola through the three
    points round the largest."""
    k = int(np.argmax(y))
    if 0 < k < len(y) - 1:
        a = np.polyfit(x[k - 1:k + 2], y[k - 1:k + 2], 2)
        if a[0] < 0:
            xm = -a[1] / (2 * a[0])
            return float(np.polyval(a, xm)), float(xm)
    return float(y[k]), float(x[k])


def wall_gradient(tw: float, t: np.ndarray, h: np.ndarray) -> float:
    """dT/dn at a wall from the wall value and the first two cell centres at
    distances *h* (second order)."""
    a, b = h[0], h[1]
    return ((t[0] - tw) * b * b - (t[1] - tw) * a * a) / (a * b * (b - a))


@dataclass
class CavityResult:
    ra: float
    n: int
    nu_flux: float          # from the solver's own wall flux (what it conserves)
    nu_grad: float          # from a second-order wall gradient
    u_max: float
    y_u: float
    v_max: float
    x_v: float
    balance: float          # (heat in - heat out) / heat in
    iterations: int
    seconds: float
    converged: bool


def cavity_metrics(res: fv2d.Result2D, ra: float) -> CavityResult:
    cs = res.case
    n = cs.nx
    q = res.boundary_heat()
    q_in, q_out = -q["west"].sum(), q["east"].sum()
    dx = np.diff(cs.xf)
    h = np.array([0.5 * dx[0], dx[0] + 0.5 * dx[1]])
    dy = np.diff(cs.yf)
    grad = np.array([wall_gradient(1.0, res.T[:2, j], h) for j in range(cs.ny)])
    nu_grad = float(-(grad * dy).sum())
    mid = n // 2
    assert abs(cs.xf[mid] - 0.5) < 1e-12
    u_max, y_u = _peak(cs.yc, res.u[mid, :])
    v_max, x_v = _peak(cs.xc, res.v[:, mid])
    return CavityResult(ra, n, q_in, nu_grad, u_max, y_u, v_max, x_v,
                        (q_in - q_out) / q_in, res.iterations, res.seconds, res.converged)


# --- forced flow over an isothermal flat plate -------------------------------------------


def flat_plate(u_inf: float = 1.0, length: float = 0.1, nx: int = 120, ny: int = 60,
               t_wall: float = 45.0, t_inf: float = 25.0) -> tuple[Case2D, float]:
    """Air along a plate from x = 0 to *length* on the floor; free slip ahead
    of it, open to the still ambient five boundary-layer thicknesses up (a
    free-slip lid there speeds the stream up as the layer thickens: +6 % on
    Nu_x at the trailing edge) and downstream. Returns the case and the
    plate's start index along x."""
    fl = Fluid.air(t_inf, g=(0.0, 0.0))
    nu = fl.mu / fl.rho
    delta = 5.0 * length / math.sqrt(u_inf * length / nu)
    x_lead = 0.2 * length
    n_up = nx // 6
    xf = np.concatenate([fv2d.stretched(-x_lead, 0.0, n_up, 2.0, one_sided="hi")[:-1],
                         fv2d.stretched(0.0, 1.1 * length, nx - n_up, 2.0, one_sided="lo")])
    yf = fv2d.stretched(0.0, 5.0 * delta, ny, 2.0, one_sided="lo")
    nxx = len(xf) - 1
    south = Side.uniform(nxx, SYMMETRY, t=t_inf)
    xc = 0.5 * (xf[1:] + xf[:-1])
    plate = xc > 0.0
    south.kind[plate] = WALL
    south.t[plate] = t_wall
    south.t_fixed[plate] = True
    cs = Case2D(xf, yf, fl,
                west=Side.uniform(ny, INLET, vn=u_inf, t=t_inf),
                east=Side.uniform(ny, OPENING, t=t_inf),
                south=south, north=Side.uniform(nxx, OPENING, t=t_inf))
    return cs, int(np.argmax(plate))


def plate_local_nu(res: fv2d.Result2D, u_inf: float, t_wall: float, t_inf: float):
    """``(x, Nu_x solved, Nu_x Pohlhausen)`` along the plate."""
    cs, fl = res.case, res.case.fluid
    q = -res.boundary_heat()["south"] / np.diff(cs.xf)    # W/m^2 into the air
    m = cs.south.kind == WALL
    x = cs.xc[m]
    h = q[m] / (t_wall - t_inf)
    nu_solved = h * x / fl.k
    re = fl.rho * u_inf * x / fl.mu
    pr = fl.mu * fl.cp / fl.k
    return x, nu_solved, 0.332 * np.sqrt(re) * pr ** (1 / 3)


# --- conjugate: a powered part on a board in a sealed box ---------------------------------

#: The board-in-a-box case (m, W/(m K), W per metre of depth): a 100 x 50 mm
#: box with its walls at 25 C; an FR4 board 80 mm long and 1.6 mm thick
#: floating 15.2 mm above the floor; a part 10.4 x 3.2 mm on its middle
#: dissipating 5 W per metre of depth. Every edge is on a 0.4 mm grid line.
BOX = {"w": 0.100, "h": 0.050, "t_wall": 25.0,
       "board": (0.010, 0.090, 0.0152, 0.0168), "k_board": 0.3,
       "part": (0.0448, 0.0552, 0.0168, 0.0200), "k_part": 20.0, "power": 5.0}


def board_in_box(cell: float = 0.0004) -> tuple[Case2D, np.ndarray, np.ndarray]:
    """The case, and the board's and the part's cell masks."""
    b = BOX
    nx, ny = round(b["w"] / cell), round(b["h"] / cell)
    xf, yf = np.linspace(0, b["w"], nx + 1), np.linspace(0, b["h"], ny + 1)
    fl = Fluid.air(b["t_wall"])
    t = b["t_wall"]
    cs = Case2D(xf, yf, fl,
                west=Side.uniform(ny, WALL, t=t, t_fixed=True),
                east=Side.uniform(ny, WALL, t=t, t_fixed=True),
                south=Side.uniform(nx, WALL, t=t, t_fixed=True),
                north=Side.uniform(nx, WALL, t=t, t_fixed=True))
    board = cs.set_solid(*b["board"], k=b["k_board"])
    part = cs.set_solid(*b["part"], k=b["k_part"], power_w_per_m=b["power"])
    return cs, board, part


# --- natural convection on an isothermal vertical plate ----------------------------------


def ostrach_g(pr: float) -> float:
    return 0.75 * math.sqrt(pr) / (0.609 + 1.221 * math.sqrt(pr) + 1.238 * pr) ** 0.25


def vertical_plate(height: float = 0.1, nx: int = 60, ny: int = 120, t_wall: float = 45.0,
                   t_inf: float = 25.0) -> Case2D:
    """A plate *height* tall on the left side, from y = 0; the left side
    below and above it free slip, the rest of the box open to still air at
    *t_inf*. Box: 0.6 height wide, 1.5 height tall, the plate from 0.2 h up."""
    fl = Fluid.air(t_inf)
    y0 = 0.2 * height
    xf = fv2d.stretched(0.0, 0.6 * height, nx, 2.5, one_sided="lo")
    n_lo = ny // 8
    n_hi = ny // 4
    yf = np.concatenate([np.linspace(0.0, y0, n_lo + 1)[:-1],
                         np.linspace(y0, y0 + height, ny - n_lo - n_hi + 1)[:-1],
                         fv2d.stretched(y0 + height, y0 + 1.5 * height, n_hi, 1.5,
                                        one_sided="lo")])
    nyy = len(yf) - 1
    yc = 0.5 * (yf[1:] + yf[:-1])
    west = Side.uniform(nyy, SYMMETRY, t=t_inf)
    on = (yc > y0) & (yc < y0 + height)
    west.kind[on] = WALL
    west.t[on] = t_wall
    west.t_fixed[on] = True
    return Case2D(xf, yf, fl, west=west,
                  east=Side.uniform(nyy, OPENING, t=t_inf),
                  south=Side.uniform(nx, OPENING, t=t_inf),
                  north=Side.uniform(nx, OPENING, t=t_inf))


def vertical_plate_nu(res: fv2d.Result2D, t_wall: float, t_inf: float):
    """``(x along the plate, Nu_x solved, Nu_x Ostrach, Nu_L solved, Nu_L Ostrach)``."""
    cs, fl = res.case, res.case.fluid
    q = -res.boundary_heat()["west"] / np.diff(cs.yf)
    m = cs.west.kind == WALL
    y0 = cs.yf[np.argmax(m)]
    x = cs.yc[m] - y0
    h = q[m] / (t_wall - t_inf)
    nu_solved = h * x / fl.k
    nu_k = fl.mu / fl.rho
    pr = fl.mu * fl.cp / fl.k
    gr = 9.80665 * fl.beta * (t_wall - t_inf) * x ** 3 / nu_k ** 2
    nu_ref = (gr / 4) ** 0.25 * ostrach_g(pr)
    length = cs.yf[np.flatnonzero(m)[-1] + 1] - y0
    q_tot = (q[m] * np.diff(cs.yf)[m]).sum()
    nu_l = q_tot / (t_wall - t_inf) / fl.k
    gr_l = 9.80665 * fl.beta * (t_wall - t_inf) * length ** 3 / nu_k ** 2
    nu_l_ref = 4.0 / 3.0 * (gr_l / 4) ** 0.25 * ostrach_g(pr)
    return x, nu_solved, nu_ref, nu_l, nu_l_ref
