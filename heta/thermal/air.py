"""Thermophysical properties of dry air at 1 atm.

Source: F. P. Incropera and D. P. DeWitt, *Fundamentals of Heat and Mass
Transfer*, Table A.4 ("Thermophysical properties of gases at atmospheric
pressure", air). The 300, 350 and 400 K rows were checked on 2 Dec 2026
against a page that reproduces the 4th edition's table (University of
Waterloo ME353, https://www.mhtlab.uwaterloo.ca/courses_old/me353/maple/tp/airprops1.html).
The 250 and 450 K rows (used only for films below 0 deg C or above
127 deg C) were checked the same day against a second source, Engineering
ToolBox "Dry air properties"
(https://engineeringtoolbox.com/dry-air-properties-d_973.html): nu, k,
alpha and Pr agree within 2.2 %; density is 1.2-1.3 % lower here than that
source and the ideal gas (the correlations use nu, k, alpha and Pr, not
density). See docs/validation.md. Columns: density rho (kg/m^3), specific heat cp
(kJ/(kg K)), dynamic viscosity mu (1e-7 N s/m^2), kinematic viscosity nu
(1e-6 m^2/s), conductivity k (1e-3 W/(m K)), diffusivity alpha (1e-6 m^2/s)
and Prandtl number Pr. ``tests/test_convection.py`` checks every row against
itself (nu = mu / rho, alpha = k / (rho cp), Pr = nu / alpha) to 1 %, which
catches a mistyped digit.

Between rows the properties are interpolated linearly in temperature. Outside 250-450 K the end rows are
used (clamped) and :func:`air_properties` reports ``clamped=True``.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

#: (T K, rho, cp kJ/kgK, mu 1e-7, nu 1e-6, k 1e-3, alpha 1e-6, Pr), Incropera Table A.4.
TABLE_A4_AIR: tuple[tuple[float, ...], ...] = (
    (250.0, 1.3947, 1.006, 159.6, 11.44, 22.3, 15.9, 0.720),
    (300.0, 1.1614, 1.007, 184.6, 15.89, 26.3, 22.5, 0.707),
    (350.0, 0.9950, 1.009, 208.2, 20.92, 30.0, 29.9, 0.700),
    (400.0, 0.8711, 1.014, 230.1, 26.41, 33.8, 38.3, 0.690),
    (450.0, 0.7740, 1.021, 250.7, 32.39, 37.3, 47.2, 0.686),
)

#: Standard gravity, m/s^2 (CGPM 1901 conventional value, exact).
G_STANDARD = 9.80665


@dataclass(frozen=True, slots=True)
class AirProperties:
    t_k: float
    rho: float      # kg/m^3
    cp: float       # J/(kg K)
    nu: float       # m^2/s
    k: float        # W/(m K)
    alpha: float    # m^2/s
    pr: float
    clamped: bool

    @property
    def beta(self) -> float:
        """Volumetric expansion coefficient of an ideal gas, 1/T (1/K)."""
        return 1.0 / self.t_k


def air_properties(t_k: float) -> AirProperties:
    """Air at 1 atm and *t_k* kelvin, interpolated in Table A.4."""
    tab = np.asarray(TABLE_A4_AIR)
    lo, hi = float(tab[0, 0]), float(tab[-1, 0])
    clamped = not (lo <= t_k <= hi)
    t = min(max(float(t_k), lo), hi)

    def col(i: int) -> float:
        return float(np.interp(t, tab[:, 0], tab[:, i]))

    return AirProperties(
        t_k=float(t_k), rho=col(1), cp=col(2) * 1e3, nu=col(4) * 1e-6,
        k=col(5) * 1e-3, alpha=col(6) * 1e-6, pr=col(7), clamped=clamped)
