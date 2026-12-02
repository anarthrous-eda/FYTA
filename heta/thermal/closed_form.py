"""Closed-form solutions the board model is checked against.

Each is a textbook result for a geometry the finite-element model can
represent exactly (a sheet with convection on its faces and no heat lost
from its edges). Equation numbers are Incropera, DeWitt, Bergman and
Lavine, *Fundamentals of Heat and Mass Transfer*, 6th ed. (2007).

* :func:`fin_rise` / :func:`fin_heat` - a straight fin of uniform section,
  adiabatic tip (Table 3.4, case B): ``theta(x) = theta_b cosh(m(L - x)) /
  cosh(mL)``, ``q_b = sqrt(h P k A_c) theta_b tanh(mL)``. For a sheet of
  thickness t losing heat from both faces, ``m = sqrt(2h / (k t))``.
* :func:`annular_fin_heat` - an annular fin of uniform thickness, adiabatic
  outer edge (Table 3.5 / eq. 3.96, Bessel functions).
* :func:`slab_rise` - a plate heated uniformly, convection on both faces:
  ``dT = q / ((h_top + h_bottom) A)``.
* :func:`series_rise` - heat crossing layers in series: ``dT = q'' sum(t/k)``.
* :func:`isothermal_plate_rise` - the temperature at which a plate's
  convection (by correlation) plus radiation carries away a given power,
  found by root-finding: the reference for the model's coefficient iteration.
"""
from __future__ import annotations

import math

from heta.thermal.convection import SIGMA_SB, natural_h


def fin_m(h: float, k: float, t_m: float) -> float:
    """``m`` of a thin sheet (thickness *t_m*) cooled on both faces, 1/m."""
    return math.sqrt(2.0 * h / (k * t_m))


def fin_rise(x_m: float, theta_b: float, h: float, k: float, t_m: float,
             length_m: float) -> float:
    m = fin_m(h, k, t_m)
    return theta_b * math.cosh(m * (length_m - x_m)) / math.cosh(m * length_m)


def fin_heat(theta_b: float, h: float, k: float, t_m: float, width_m: float,
             length_m: float) -> float:
    """Heat entering the fin's base, W (ignoring its edges' perimeter)."""
    m = fin_m(h, k, t_m)
    return k * t_m * width_m * m * theta_b * math.tanh(m * length_m)


def annular_fin_heat(theta_b: float, h: float, k: float, t_m: float,
                     r1_m: float, r2_m: float) -> float:
    """Heat entering an annular fin at its inner radius r1 (held at
    theta_b), adiabatic at r2, both faces cooled (Incropera eq. 3.96 with
    m = sqrt(2h / (k t)))."""
    from scipy.special import i0, i1, k0, k1

    m = fin_m(h, k, t_m)
    num = k1(m * r1_m) * i1(m * r2_m) - i1(m * r1_m) * k1(m * r2_m)
    den = k0(m * r1_m) * i1(m * r2_m) + i0(m * r1_m) * k1(m * r2_m)
    return 2.0 * math.pi * k * t_m * r1_m * theta_b * m * num / den


def slab_rise(power_w: float, area_m2: float, h_top: float, h_bottom: float) -> float:
    return power_w / ((h_top + h_bottom) * area_m2)


def series_rise(flux_w_m2: float, layers: list[tuple[float, float]]) -> float:
    """``(thickness m, k W/mK)`` layers in series."""
    return flux_w_m2 * sum(t / k for t, k in layers)


def isothermal_plate_rise(power_w: float, area_one_face_m2: float, face_up: str,
                          face_down: str, length_m: float, ambient_c: float,
                          emissivity: float) -> float:
    """Rise of an isothermal plate shedding *power_w* from both faces by
    natural convection (``face_up`` / ``face_down`` are the faces' kinds,
    e.g. both ``"vertical"``) and radiation (eq. 1.7 with the surroundings
    at ambient)."""
    from scipy.optimize import brentq

    def residual(dt: float) -> float:
        ts = ambient_c + dt
        q = 0.0
        for face in (face_up, face_down):
            hc = natural_h(face, ts, ambient_c, length_m).h
            q += hc * area_one_face_m2 * dt
            q += emissivity * SIGMA_SB * area_one_face_m2 * (
                (ts + 273.15) ** 4 - (ambient_c + 273.15) ** 4)
        return q - power_w

    return float(brentq(residual, 1e-6, 1000.0, xtol=1e-10))
