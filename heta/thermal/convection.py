"""Heat-transfer coefficients from a board face to the air around it.

Every correlation names its source; the equation numbers are those of
Incropera, DeWitt, Bergman and Lavine, *Fundamentals of Heat and Mass
Transfer* (6th ed. 2007; the forced-convection and radiation numbers
were not checked against a copy). Air properties are taken at the film
temperature ``(T_s + T_inf) / 2`` (:mod:`heta.thermal.air`), as those
correlations are stated.

Natural convection (``Ra = g beta dT L^3 / (nu alpha)``):

* **Vertical plate**, Churchill and Chu (1975), Incropera eq. 9.26, valid for
  all Ra: ``Nu_L = {0.825 + 0.387 Ra^(1/6) / [1 + (0.492/Pr)^(9/16)]^(8/27)}^2``,
  with L the plate height.
* **Horizontal plate, hot face up** (the top of a flat-lying board), Incropera
  eq. 9.30 / 9.31 (after Lloyd and Moran 1974): ``Nu_L = 0.54 Ra^(1/4)`` for
  1e4 <= Ra <= 1e7, ``0.15 Ra^(1/3)`` for 1e7 <= Ra <= 1e11; L = area /
  perimeter. This is the least settled of the three cases (newer work, e.g.
  arXiv 2201.02612, proposes other forms).
* **Horizontal plate, hot face down** (the underside), Incropera eq. 9.32:
  ``Nu_L = 0.27 Ra^(1/4)`` for 1e5 <= Ra <= 1e10, L = area / perimeter.
  (The 7th edition is reported to replace it with Raithby and Hollands'
  ``0.52 Ra^(1/5)``; that form could not be confirmed from a readable source
  on 2 Dec 2026, so it is not used.)

The 6th-edition forms above were checked against a course handout that
reproduces them with their equation numbers (BYU ME340, "Free Convection
External", https://www.et.byu.edu/~vps/ME340/TABLES/9.2.pdf).

Outside a correlation's Ra range the formula is still used (extrapolated) and
the result says so (:attr:`FaceCoefficient.extrapolated`).

Forced convection over a flat plate, parallel flow, the whole length L in
the flow direction: laminar ``Nu_L = 0.664 Re^(1/2) Pr^(1/3)`` (eq. 7.30) for
Re <= 5e5; mixed laminar / turbulent ``Nu_L = (0.037 Re^(4/5) - 871) Pr^(1/3)``
(eq. 7.38) above it. A board in an enclosure with parts on it is rougher than
the plate these assume; treat the result as a starting estimate.

Radiation, linearised (eq. 1.9): ``h_r = eps sigma (T_s + T_sur)(T_s^2 + T_sur^2)``,
so that ``h_r (T_s - T_sur) = eps sigma (T_s^4 - T_sur^4)`` exactly at the
face temperature the iteration converges to. The surroundings are taken to be
at the ambient air temperature and black (a face that sees a large room).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from heta.thermal.air import G_STANDARD, air_properties

#: Stefan-Boltzmann constant, W/(m^2 K^4) (CODATA 2018 recommended value,
#: exact in the 2019 SI).
SIGMA_SB = 5.670374419e-8

ORIENT_HORIZONTAL = "horizontal"
ORIENT_VERTICAL = "vertical"

FACE_UP = "up"          # a horizontal board's top face
FACE_DOWN = "down"      # a horizontal board's bottom face
FACE_VERTICAL = "vertical"

KELVIN = 273.15


@dataclass(frozen=True, slots=True)
class FaceCoefficient:
    """A face's convection coefficient and how it was found."""
    h: float                # W/(m^2 K)
    nusselt: float
    rayleigh: float         # Rayleigh (natural) or Reynolds (forced) number
    length_m: float
    correlation: str
    extrapolated: bool


def rayleigh(dt: float, length_m: float, t_film_k: float) -> float:
    a = air_properties(t_film_k)
    return G_STANDARD * a.beta * abs(dt) * length_m ** 3 / (a.nu * a.alpha)


def churchill_chu_nu(ra: float, pr: float) -> float:
    """Churchill and Chu (1975) for a vertical plate, all Ra (Incropera eq. 9.26)."""
    return (0.825 + 0.387 * ra ** (1.0 / 6.0)
            / (1.0 + (0.492 / pr) ** (9.0 / 16.0)) ** (8.0 / 27.0)) ** 2


def natural_h(face: str, t_surface_c: float, t_ambient_c: float,
              length_m: float) -> FaceCoefficient:
    """Natural-convection coefficient of one face.

    *length_m* is the plate height for :data:`FACE_VERTICAL` and area /
    perimeter for a horizontal face. A face at or below ambient gets the
    coefficient for a very small temperature difference (the correlations'
    cold-face cases are the hot-face ones mirrored: a cold face up behaves as
    a hot face down)."""
    dt = t_surface_c - t_ambient_c
    if dt < 0.0 and face in (FACE_UP, FACE_DOWN):
        face = FACE_DOWN if face == FACE_UP else FACE_UP
    dt = max(abs(dt), 1e-3)
    t_film = 0.5 * (t_surface_c + t_ambient_c) + KELVIN
    a = air_properties(t_film)
    ra = rayleigh(dt, length_m, t_film)
    if face == FACE_VERTICAL:
        nu = churchill_chu_nu(ra, a.pr)
        name, extrap = "Churchill-Chu vertical plate (Incropera eq. 9.26)", False
    elif face == FACE_UP:
        if ra < 1e7:
            nu, name = 0.54 * ra ** 0.25, "hot face up, 0.54 Ra^1/4 (Incropera eq. 9.30)"
            extrap = ra < 1e4
        else:
            nu, name = 0.15 * ra ** (1.0 / 3.0), "hot face up, 0.15 Ra^1/3 (Incropera eq. 9.31)"
            extrap = ra > 1e11
    elif face == FACE_DOWN:
        nu = 0.27 * ra ** 0.25
        name = "hot face down, 0.27 Ra^1/4 (Incropera eq. 9.32)"
        extrap = not (1e5 <= ra <= 1e10)
    else:
        raise ValueError(f"unknown face {face!r}")
    return FaceCoefficient(h=nu * a.k / length_m, nusselt=nu, rayleigh=ra,
                           length_m=length_m, correlation=name,
                           extrapolated=extrap or a.clamped)


def forced_h(air_speed_m_s: float, t_surface_c: float, t_ambient_c: float,
             length_m: float) -> FaceCoefficient:
    """Average coefficient of a flat plate in parallel flow (Incropera eq.
    7.30 laminar, 7.38 mixed). *length_m* is the length in the flow
    direction."""
    t_film = 0.5 * (t_surface_c + t_ambient_c) + KELVIN
    a = air_properties(t_film)
    re = max(air_speed_m_s, 0.0) * length_m / a.nu
    if re <= 5e5:
        nu, name = 0.664 * math.sqrt(re) * a.pr ** (1 / 3), "laminar flat plate (Incropera eq. 7.30)"
    else:
        nu = (0.037 * re ** 0.8 - 871.0) * a.pr ** (1 / 3)
        name = "mixed flat plate (Incropera eq. 7.38)"
    return FaceCoefficient(h=nu * a.k / length_m, nusselt=nu, rayleigh=re,
                           length_m=length_m, correlation=name,
                           extrapolated=re > 1e8 or a.clamped)


def radiation_h(emissivity: float, t_surface_c, t_surround_c: float):
    """Linearised radiation coefficient (Incropera eq. 1.9), W/(m^2 K).
    Works on scalars and numpy arrays of surface temperature."""
    ts = t_surface_c + KELVIN
    tr = t_surround_c + KELVIN
    return emissivity * SIGMA_SB * (ts + tr) * (ts * ts + tr * tr)


def gap_h(gap_m: float, t_mean_c: float, emissivity_1: float, emissivity_2: float) -> float:
    """Conductance per unit area (W/(m^2 K)) of a thin still air gap between
    two parallel faces: conduction through the air, k / gap (no convection
    sets in below Ra = 1708, Incropera section 9.8, which a sub-millimetre
    gap is far below), plus radiation between two large parallel grey
    plates, 4 sigma T^3 / (1/e1 + 1/e2 - 1) (Incropera eq. 13.24,
    linearised about the gap's mean temperature)."""
    t = t_mean_c + KELVIN
    k_air = air_properties(t).k
    e = 1.0 / max(1.0 / max(emissivity_1, 1e-3) + 1.0 / max(emissivity_2, 1e-3) - 1.0, 1e-9)
    return k_air / max(gap_m, 1e-9) + 4.0 * SIGMA_SB * t ** 3 * e
