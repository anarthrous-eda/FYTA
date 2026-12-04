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
* :func:`plate_disc_source` - **spreading in a thin plate**: a disc of
  radius a heated uniformly at the centre of a circular plate of radius b,
  both faces cooled, edge adiabatic. Solving the fin equation
  ``k t (1/r)(r theta')' - H theta + q''(r) = 0`` (H = h_top + h_bottom)
  piecewise in modified Bessel functions (I0 inside; I0 and K0 outside,
  zero slope at b; theta and theta' continuous at a). Derived here; the
  same construction as Incropera section 3.6.
* :func:`slab_disc_source` - **spreading through a thick disc**: the same
  source on the top face of an isotropic disc of thickness t, the rest of
  the top and the edge adiabatic, the bottom cooled at h. The exact
  separation-of-variables series in ``J0(lambda_n r)`` with
  ``J1(lambda_n b) = 0`` (the form Yovanovich and co-workers use for
  spreading resistance in flux channels, e.g. Muzychka, Culham and Yovanovich,
  J. Electronic Packaging 125 (2003) 178). Derived here, term by term.
"""
from __future__ import annotations

import math

from fyta.thermal.convection import SIGMA_SB, natural_h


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


def plate_disc_source(power_w: float, a_m: float, b_m: float, k: float, t_m: float,
                      h_total: float) -> tuple[float, float, float]:
    """``(centre rise, mean rise over the source, mean rise over the plate)``
    (K) of a thin plate heated over a central disc (see the module doc)."""
    from scipy.special import i0, i1, k0, k1

    q = power_w / (math.pi * a_m * a_m)
    m = math.sqrt(h_total / (k * t_m))
    ma, mb = m * a_m, m * b_m
    # theta_in = q/H + c1 I0(mr); theta_out = c3 (K1(mb)/I1(mb) I0(mr) + K0(mr)).
    g = k1(mb) / i1(mb)
    # Continuity of theta and theta' at a:
    #   q/H + c1 I0(ma) = c3 (g I0(ma) + K0(ma))
    #   c1 I1(ma)       = c3 (g I1(ma) - K1(ma))
    c3 = (q / h_total) / ((g * i0(ma) + k0(ma))
                          - i0(ma) * (g * i1(ma) - k1(ma)) / i1(ma))
    c1 = c3 * (g * i1(ma) - k1(ma)) / i1(ma)
    centre = q / h_total + c1
    mean_source = q / h_total + c1 * 2.0 * i1(ma) / ma
    mean_plate = power_w / (h_total * math.pi * b_m * b_m)
    return float(centre), float(mean_source), float(mean_plate)


def slab_disc_source(power_w: float, a_m: float, b_m: float, k: float, t_m: float,
                     h_bottom: float, n_terms: int = 4000, z_m: float = 0.0
                     ) -> tuple[float, float]:
    """``(centre rise, mean rise over the source's radius)`` (K) at depth
    *z_m* below the top face (0: on it) of a thick disc heated over a
    central disc of its top face (see the module doc).

    With the flux expanded as ``q(r) = q0 + sum q_n J0(lambda_n r)``, each
    term's top-face rise is ``q_n / (k lambda_n) phi_n`` with
    ``phi_n = (1 + beta tanh(lambda t)) / (tanh(lambda t) + beta)``,
    ``beta = h / (k lambda)``; the mean term (uniform flux q0 = P / (pi b^2))
    rises ``q0 ((t - z)/k + 1/h)``. At depth z each term scales by
    ``f(z) / f(0)``, ``f(z) = cosh(lambda (t - z)) + beta sinh(lambda (t - z))``."""
    import numpy as np
    from scipy.special import j0, j1, jn_zeros

    q = power_w / (math.pi * a_m * a_m)
    q0 = power_w / (math.pi * b_m * b_m)
    lam = jn_zeros(1, n_terms) / b_m
    qn = 2.0 * q * a_m * j1(lam * a_m) / (lam * b_m * b_m * j0(lam * b_m) ** 2)
    th = np.tanh(lam * t_m)
    beta = h_bottom / (k * lam)
    phi = (1.0 + beta * th) / (th + beta)
    if z_m > 0.0:
        # f(z)/f(0), written with decaying exponentials so it cannot overflow.
        num = (1.0 + beta) * np.exp(-lam * z_m) + (1.0 - beta) * np.exp(-lam * (2 * t_m - z_m))
        den = (1.0 + beta) + (1.0 - beta) * np.exp(-2.0 * lam * t_m)
        phi = phi * num / den
    terms = qn * phi / (k * lam)
    base = q0 * ((t_m - z_m) / k + 1.0 / h_bottom)
    centre = base + float(terms.sum())
    mean_source = base + float((terms * 2.0 * j1(lam * a_m) / (lam * a_m)).sum())
    return centre, mean_source
