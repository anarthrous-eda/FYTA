"""The heatmap colour schemes and their lookup tables.

FYTA's own ramp (PLAN section 2, "Colour ramp"; the logo's die uses the same
stops) is the default: cool to hot ``#1b2a8c``, ``#00a6d6``, ``#ffe14d``,
``#ff7a1a``, ``#e8261b``. It is registered with matplotlib as
``fyta_thermal`` so the copied FYPA colour bar and the LUT build treat it
like any built-in scheme (FYPA's ``display._register_custom_colormaps``
pattern).
"""
from __future__ import annotations

import matplotlib
import numpy as np

THERMAL_STOPS: tuple[str, ...] = ("#1b2a8c", "#00a6d6", "#ffe14d", "#ff7a1a", "#e8261b")
THERMAL_CMAP = "fyta_thermal"


def _register() -> None:
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list(THERMAL_CMAP, list(THERMAL_STOPS), N=256)
    matplotlib.colormaps.register(cmap, name=THERMAL_CMAP, force=True)


_register()

#: ``(display name, matplotlib name)`` for the colour-scale menu; index 0 is
#: the default.
HEATMAP_COLORMAPS: tuple[tuple[str, str], ...] = (
    ("FYTA thermal (default)", THERMAL_CMAP),
    ("Inferno", "inferno"),
    ("Turbo", "turbo"),
    ("Viridis", "viridis"),
    ("Grayscale", "gray"),
    # Diverging, for a scenario's change from the design (white = no change).
    ("Blue-red (change)", "RdBu_r"),
)


def cmap_lut(name: str = THERMAL_CMAP) -> np.ndarray:
    """A (256, 4) uint8 RGBA table of *name* for the GL viewer."""
    samples = matplotlib.colormaps[name](np.linspace(0.0, 1.0, 256))
    return (samples * 255.0).astype(np.uint8)
