"""View factors for a hot object facing the board.

The share of a board face's view that an object fills, for the Conditions
tab's hot object (:attr:`fyta.settings.ThermalSettings.hot_view_top`).

:func:`parallel_discs` is the coaxial parallel discs of Incropera,
*Fundamentals of Heat and Mass Transfer* (6th ed.), Table 13.2:

    R_i = r_i / L,  R_j = r_j / L,  S = 1 + (1 + R_j^2) / R_i^2
    F_ij = (S - sqrt(S^2 - 4 (r_j / r_i)^2)) / 2

:func:`facing` takes the board and the object as discs of their own areas,
centred on each other, a fair stand-in for a roughly square object over a
roughly square board. It is only a guide: an offset or tilted object sees
less of the board.
"""
from __future__ import annotations

import math


def parallel_discs(r_i: float, r_j: float, distance: float) -> float:
    """View factor from disc *i* (radius *r_i*) to the coaxial parallel disc
    *j* (*r_j*) at *distance* (any one length unit)."""
    if r_i <= 0 or r_j <= 0:
        return 0.0
    if distance <= 0:
        return min(1.0, (r_j / r_i) ** 2)
    ri, rj = r_i / distance, r_j / distance
    s = 1.0 + (1.0 + rj * rj) / (ri * ri)
    f = 0.5 * (s - math.sqrt(max(s * s - 4.0 * (r_j / r_i) ** 2, 0.0)))
    return min(max(f, 0.0), 1.0)


def facing(board_area: float, object_area: float, distance: float) -> float:
    """The share of a board face's view (area *board_area*) filled by an
    object of *object_area* facing it, centred, *distance* away (any one
    unit, areas in its square)."""
    return parallel_discs(math.sqrt(max(board_area, 0.0) / math.pi),
                          math.sqrt(max(object_area, 0.0) / math.pi), distance)
