"""Heat-transfer coefficients from a board face to the air around it.

Every correlation names its source; the equation numbers are those of
Incropera, DeWitt, Bergman and Lavine, *Fundamentals of Heat and Mass
Transfer* (6th ed. 2007; the forced-convection and radiation numbers
were not checked against a copy). Air properties are taken at the film
temperature ``(T_s + T_inf) / 2`` (:mod:`fyta.thermal.air`), as those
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

Local forced convection along the flow (used with ``local_h``): laminar
``Nu_x = 0.332 Re_x^(1/2) Pr^(1/3)`` (eq. 7.23) up to Re_x = 5e5, turbulent
``Nu_x = 0.0296 Re_x^(4/5) Pr^(1/3)`` (eq. 7.36) above it, x the distance from
the board's leading edge. The laminar form averages to eq. 7.30 over a plate.
x is held at least :data:`LOCAL_X_MIN_MM` so the leading edge's singular
coefficient (integrable over a plate, not at one node) stays finite.

**Altitude.** The correlations use Table A.4's air at 1 atm. At a pressure
ratio p / p0 the density scales by it and so do 1/nu and 1/alpha (mu, k, cp
and Pr barely depend on pressure: ideal gas), so Re scales by p / p0 and Ra by
(p / p0)^2. The pressure ratio at an altitude comes from the International
Standard Atmosphere's troposphere formula (ISO 2533:1975),
``p / p0 = (1 - 2.25577e-5 h)^5.25588`` with h in metres.

Radiation, linearised (eq. 1.9): ``h_r = eps sigma (T_s + T_sur)(T_s^2 + T_sur^2)``,
so that ``h_r (T_s - T_sur) = eps sigma (T_s^4 - T_sur^4)`` exactly at the
face temperature the iteration converges to. The surroundings are taken to be
at the ambient air temperature and black (a face that sees a large room).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import dataclasses

import numpy as np

from fyta.thermal.air import G_STANDARD, AirProperties, air_properties

#: Stefan-Boltzmann constant, W/(m^2 K^4) (CODATA 2018 recommended value,
#: exact in the 2019 SI).
SIGMA_SB = 5.670374419e-8

ORIENT_HORIZONTAL = "horizontal"
ORIENT_VERTICAL = "vertical"

FACE_UP = "up"          # a horizontal board's top face
FACE_DOWN = "down"      # a horizontal board's bottom face
FACE_VERTICAL = "vertical"

#: Rayleigh number where a hot, upward-facing plate changes equations.
_UPWARD_TRANSITION = 1e7

KELVIN = 273.15
#: Assumption: the smallest leading-edge distance a local coefficient is
#: taken at (mm), so the node on the leading edge gets a finite value.
LOCAL_X_MIN_MM = 0.5


def pressure_ratio(altitude_m: float) -> float:
    """p / p0 at *altitude_m* in the ISA troposphere (ISO 2533:1975)."""
    h = min(max(float(altitude_m), -500.0), 11000.0)
    return (1.0 - 2.25577e-5 * h) ** 5.25588


def air_at(t_k: float, p_ratio: float = 1.0) -> AirProperties:
    """Air at *t_k* and *p_ratio* atmospheres: Table A.4 with density, nu and
    alpha scaled for the pressure (ideal gas)."""
    a = air_properties(t_k)
    if p_ratio == 1.0:
        return a
    r = max(float(p_ratio), 1e-3)
    return dataclasses.replace(a, rho=a.rho * r, nu=a.nu / r, alpha=a.alpha / r)


@dataclass(frozen=True, slots=True)
class FaceCoefficient:
    """A face's convection coefficient and how it was found."""
    h: float                # W/(m^2 K)
    nusselt: float
    rayleigh: float         # Rayleigh (natural) or Reynolds (forced) number
    length_m: float
    correlation: str
    extrapolated: bool


def rayleigh(dt: float, length_m: float, t_film_k: float, p_ratio: float = 1.0) -> float:
    a = air_at(t_film_k, p_ratio)
    return G_STANDARD * a.beta * abs(dt) * length_m ** 3 / (a.nu * a.alpha)


def churchill_chu_nu(ra: float, pr: float) -> float:
    """Churchill and Chu (1975) for a vertical plate, all Ra (Incropera eq. 9.26)."""
    return (0.825 + 0.387 * ra ** (1.0 / 6.0)
            / (1.0 + (0.492 / pr) ** (9.0 / 16.0)) ** (8.0 / 27.0)) ** 2


def continuous_natural_h(face: str, t_ambient_c: float, length_m: float,
                         p_ratio: float = 1.0) -> bool:
    """Can the hot plate safely use a slope to estimate its next rise?

    The upward correlation jumps when it changes equation. For a hot
    plate, ΔT / T_film is below two and the air's nu and alpha in Table
    A.4 increase with temperature. Using their ambient values therefore
    bounds Ra for every positive rise at this pressure."""
    if face != FACE_UP:
        return True
    ambient_k = t_ambient_c + KELVIN
    if ambient_k < 1e-3:
        return False
    a = air_at(ambient_k, p_ratio)
    return 2 * G_STANDARD * length_m ** 3 < _UPWARD_TRANSITION * a.nu * a.alpha


def natural_h(face: str, t_surface_c: float, t_ambient_c: float,
              length_m: float, p_ratio: float = 1.0) -> FaceCoefficient:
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
    a = air_at(t_film, p_ratio)
    ra = rayleigh(dt, length_m, t_film, p_ratio)
    if face == FACE_VERTICAL:
        nu = churchill_chu_nu(ra, a.pr)
        name, extrap = "Churchill-Chu vertical plate (Incropera eq. 9.26)", False
    elif face == FACE_UP:
        if ra < _UPWARD_TRANSITION:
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
             length_m: float, p_ratio: float = 1.0) -> FaceCoefficient:
    """Average coefficient of a flat plate in parallel flow (Incropera eq.
    7.30 laminar, 7.38 mixed). *length_m* is the length in the flow
    direction."""
    t_film = 0.5 * (t_surface_c + t_ambient_c) + KELVIN
    a = air_at(t_film, p_ratio)
    re = max(air_speed_m_s, 0.0) * length_m / a.nu
    if re <= 5e5:
        nu, name = 0.664 * math.sqrt(re) * a.pr ** (1 / 3), "laminar flat plate (Incropera eq. 7.30)"
    else:
        nu = (0.037 * re ** 0.8 - 871.0) * a.pr ** (1 / 3)
        name = "mixed flat plate (Incropera eq. 7.38)"
    return FaceCoefficient(h=nu * a.k / length_m, nusselt=nu, rayleigh=re,
                           length_m=length_m, correlation=name,
                           extrapolated=re > 1e8 or a.clamped)


def forced_h_local(air_speed_m_s: float, x_mm, t_surface_c: float, t_ambient_c: float,
                   p_ratio: float = 1.0) -> np.ndarray:
    """Local coefficient (W/(m^2 K)) at distances *x_mm* from the leading edge
    of a flat plate in parallel flow: Incropera eq. 7.23 (laminar) and 7.36
    (turbulent, Re_x > 5e5). Air at the film temperature of the face's mean."""
    t_film = 0.5 * (t_surface_c + t_ambient_c) + KELVIN
    a = air_at(t_film, p_ratio)
    x = np.maximum(np.asarray(x_mm, dtype=np.float64), LOCAL_X_MIN_MM) * 1e-3
    re = max(air_speed_m_s, 0.0) * x / a.nu
    pr3 = a.pr ** (1.0 / 3.0)
    nu = np.where(re <= 5e5, 0.332 * np.sqrt(re) * pr3, 0.0296 * re ** 0.8 * pr3)
    return nu * a.k / x


def radiation_h(emissivity: float, t_surface_c, t_surround_c):
    """Linearised radiation coefficient (Incropera eq. 1.9), W/(m^2 K).
    Works on scalars and numpy arrays of surface and surroundings
    temperature (each node its own, with solved air's view factors)."""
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
