"""A fan against the system it blows through: the operating point.

A fan's data sheet gives its static pressure against its volume flow (its
*curve*, falling from the shut-off pressure at no flow to no pressure at its
free-air flow). The system it blows through (the duct, filters, vents, the
boards in it) resists with a pressure drop that, in the turbulent flow of a
cooling duct, rises with the square of the flow: ``dP = dP_ref (Q /
Q_ref)^2``, set by one measured or estimated point. The fan runs where the
two meet (the standard fan-system matching; see e.g. any fan maker's
application note on system impedance curves). With the square law, a
system twice as restrictive moves the point down the fan's curve, so the
air speed is an output rather than a guess.

The curve is interpolated linearly between its points, held at its first
pressure below its first flow, and zero beyond its last flow.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class OperatingPoint:
    flow_m3_h: float
    pressure_pa: float


def fan_pressure(curve: list[list[float]], q_m3_h: float) -> float:
    """The fan's static pressure (Pa) at *q_m3_h*."""
    if not curve:
        return 0.0
    qs = np.array([p[0] for p in curve], dtype=float)
    ps = np.array([p[1] for p in curve], dtype=float)
    if q_m3_h > qs[-1]:
        return 0.0
    return float(np.interp(q_m3_h, qs, ps))


def system_pressure(q_m3_h: float, dp_ref_pa: float, q_ref_m3_h: float) -> float:
    """The system's pressure drop (Pa) at *q_m3_h*: the square law."""
    return dp_ref_pa * (q_m3_h / max(q_ref_m3_h, 1e-12)) ** 2


def operating_point(curve: list[list[float]], dp_ref_pa: float, q_ref_m3_h: float
                    ) -> OperatingPoint | None:
    """Where the fan's curve meets the system's (None without a curve)."""
    if len(curve) < 2:
        return None
    q_max = float(max(p[0] for p in curve))
    lo, hi = 0.0, q_max

    def f(q: float) -> float:
        return fan_pressure(curve, q) - system_pressure(q, dp_ref_pa, q_ref_m3_h)

    if f(lo) <= 0:
        return OperatingPoint(0.0, 0.0)
    if f(hi) >= 0:
        return OperatingPoint(q_max, fan_pressure(curve, q_max))
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if f(mid) > 0:
            lo = mid
        else:
            hi = mid
    q = 0.5 * (lo + hi)
    return OperatingPoint(q, system_pressure(q, dp_ref_pa, q_ref_m3_h))
